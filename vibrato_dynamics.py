from __future__ import annotations

"""
vibrato_dynamics.py
===================

Dynamic vibrato analysis module for Vibrato Scope 2.0.

This module was designed to complement the existing cycle-based, regularity,
and contour-model layers already available in Vibrato Scope. Its goal is to
provide an explicitly time-varying, pedagogically interpretable description of
vibrato behavior from a *single* pitch contour, without averaging multiple f0
tracking methods together.

Main design principles
----------------------
1. Use one pitch contour at a time. The caller selects the preferred pitch
   extraction method before entering this module.
2. Separate slow pitch drift from vibrato modulation.
3. Estimate vibrato extent and vibrato rate as continuous functions of time.
4. Detect whether the selected ROI likely contains:
   - a full vibrato episode,
   - only a stable vibrato excerpt,
   - onset-to-steady material,
   - steady-to-offset material, or
   - a partial / uncertain fragment.
5. Generate teacher-facing feedback in plain English.
6. Optionally estimate observed RMS-envelope FM/AM coupling when the raw audio
   signal is available. This describes the relationship between F0 modulation
   and the RMS amplitude envelope, not proof of active amplitude vibrato.
7. Produce an attractive multi-panel figure suitable for reports or GUI export.

Important interpretation note
-----------------------------
This module is intentionally robust to different ROI strategies:
- If the user selects only the most stable part of a vibrato, the module should
  *not* force onset / offset conclusions.
- If the user selects the full vibrato event, the module attempts to describe
  emergence, stabilization, steady state, and release.
- In batch mode, pre-edited files may contain full events or only partial
  excerpts; the result explicitly labels the detected excerpt type.

The present implementation favors transparency and interpretability over opaque
machine-learning decisions. All major steps are documented in code comments so
future developers can audit or extend the logic.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

from scipy.interpolate import interp1d, PchipInterpolator
from scipy.signal import (
    butter, filtfilt, hilbert, savgol_filter, find_peaks, freqz, savgol_coeffs
)

from utils import make_uniform_time_grid


# -----------------------------------------------------------------------------
# Defaults and GUI-friendly help text
# -----------------------------------------------------------------------------

VIBRATO_DYNAMICS_DEFAULTS: Dict[str, float | str | bool] = {
    # Resampling
    "resample_fs": 100.0,
    "resample_method": "linear",   # linear | pchip | cubic

    # Reference-line estimation (slow intended pitch / drift)
    "reference_window_s": 0.45,
    "reference_method": "lowpass",       # lowpass | rolling_median
    "reference_lowpass_cutoff_hz": 0.0,  # <=0: derive from reference_window_s
    "reference_lowpass_order": 4,
    "reference_savgol_ms": 251.0,
    "reference_savgol_polyorder": 2,

    # Vibrato isolation
    "bandpass_low_hz": 2.0,
    "bandpass_high_hz": 15.0,
    "bandpass_order": 4,
    "post_bandpass_savgol_ms": 61.0,
    "post_bandpass_savgol_polyorder": 2,

    # Dynamic extent / rate smoothing
    "extent_savgol_ms": 121.0,
    "extent_savgol_polyorder": 2,
    "correct_dynamic_extent_filter_gain": True,
    "dynamic_extent_gain_floor": 0.15,
    "rate_savgol_ms": 161.0,
    "rate_savgol_polyorder": 2,
    "cycle_synchronous_smoothing": True,
    # Core FM verification candidate definition (off by default; see
    # DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS and the GUI corefm_definition).
    "period_synchronous_tracks": False,
    "stable_stats_exclude_edge_guard": True,
    "rfc_within_cycle": True,

    # Onset / stability thresholds
    "emergence_ratio": 0.20,
    "stable_extent_tolerance_ratio": 0.25,
    "stable_rate_tolerance_ratio": 0.15,
    "min_stable_duration_s": 0.25,
    "min_emergence_duration_s": 0.08,
    "release_energy_ratio": 0.35,

    # ROI-edge interpretation guards
    "edge_guard_cycles": 2.0,
    "edge_guard_min_s": 0.18,
    "excerpt_context_s": 0.20,

    # Phase cleanup
    "min_phase_duration_s": 0.06,
    "merge_short_gaps_s": 0.08,

    # Optional observed RMS-envelope FM/AM coupling.
    # This relates F0 modulation to the RMS amplitude envelope.
    # It does not distinguish source-level AM from source-filter effects,
    # microphone distance, compression, vowel changes, or recording artifacts.
    "compute_amplitude_coupling": True,
    "rms_window_ms": 40.0,
    "rms_floor_db": -120.0,

    # Phase-sensitive regularity extensions
    "initial_polarity_window_s": 0.08,
    "phase_active_energy_threshold": 0.20,
    "phase_slip_rate_deviation_hz": 2.0,
    "phase_slip_relative_deviation": 0.40,

    # Phase-dynamic continuity combines phase-slip behavior with dynamic
    # stability and fragmentation. This avoids implying that "phase continuity"
    # alone means the whole vibrato event is dynamically stable.
    "phase_dynamic_weight_phase_slip": 0.50,
    "phase_dynamic_weight_stability": 0.30,
    "phase_dynamic_weight_fragmentation": 0.20,

    # Upper/lower excursion symmetry
    "excursion_prominence_cents": 3.0,
    "excursion_balance_threshold_percent": 10.0,

    # Feedback behavior
    "feedback_style": "pedagogical",  # pedagogical | technical

    # ------------------------------------------------------------------
    # VibratoScope 2.2.0 corrections (False reproduces the 2.1.x results)
    # ------------------------------------------------------------------
    "dynamics_2_2_corrections": True,
    # Gaps between pitch frames longer than max(this, 2.5 frame hops) are
    # not bridged.  The value equals merge_short_gaps_s: a stretch without
    # vibrato must exceed 0.08 s to count as an interruption, so a tracker
    # dropout of a few frames (for example on the steep flank of a
    # non-sinusoidal vibrato) must not cut the contour either.
    "max_bridged_gap_s": 0.08,
    # Voiced segments shorter than this are not analysed (about two cycles).
    "min_segment_s": 0.35,
    # Linear-prediction extension of each segment before filtering and
    # before the Hilbert transform, and the fraction of a vibrato period
    # set to NaN at each segment end afterwards.
    "edge_extension_s": 1.0,
    "edge_extension_ar_order": 24,
    "edge_trim_cycles": 0.5,
    # Absolute floor: an excerpt whose core half-extent is below this value
    # has no vibrato (same value as min_half_extent of the cycle analysis).
    "min_vibrato_half_extent_cents": 10.0,
    # Compensate the amplitude loss of linear interpolation from the pitch
    # frame hop to the analysis grid.
    "compensate_input_hop": True,
    # Phase slips: phase excess, in cycles, within a window of
    # phase_slip_window_cycles of a period, that counts as a slip.
    "phase_slip_window_cycles": 0.5,
    "phase_slip_min_cycles": 0.15,
    # A slip must also stand out from the excerpt's own within-cycle and
    # cycle-to-cycle rate variation (waveform shape, period jitter): the
    # threshold is at least this factor times the 90th percentile of the
    # absolute phase excess of the excerpt.
    "phase_slip_ripple_factor": 1.5,
    # A slip is brief: its short-window rate deviation must be at least this
    # many times the one-period deviation at the same instant (0 = off).
    "phase_slip_localisation_ratio": 1.5,
    # First movement: smallest extremum, as a fraction of the core
    # half-extent, that counts as the first movement of the vibrato.
    "first_movement_min_fraction": 0.10,
    # Smoothing of the drift-removed contour before the half peak-to-peak
    # extent is read (Savitzky-Golay, order post_bandpass_savgol_polyorder).
    "half_p2p_smoothing_ms": 41.0,
}


# Options that reproduce the VibratoScope 2.0.3 dynamics definitions.  The
# published Core FM index (2.0.3, Zenodo 10.5281/zenodo.23670255) is computed
# by the integrated-regularity layer from a dynamics result; to keep that index
# unchanged, the GUI computes the integrated layer from a dynamics run with
# these options, while the Dynamics_* outputs use the 2.1.0 corrections.
DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS: Dict[str, float | str | bool] = {
    "period_synchronous_tracks": False,
    "cycle_synchronous_smoothing": False,
    "stable_stats_exclude_edge_guard": False,
    "rfc_within_cycle": False,
    "phase_slip_relative_deviation": 0.50,
    # 2.2.0: the compatibility set also switches off the 2.2.0 corrections
    # of this module, so the published values stay reproducible.
    "dynamics_2_2_corrections": False,
}


VIBRATO_DYNAMICS_OPTION_HELP: Dict[str, str] = {
    "resample_fs": (
        "Dynamics resampling frequency\n\n"
        "What it is:\n"
        "This sets the uniform sampling rate used internally to build the dynamic vibrato model.\n\n"
        "If you increase it:\n"
        "You get finer time resolution, which may capture faster local changes more precisely, but the analysis may become a little more sensitive to noisy contours.\n\n"
        "If you decrease it:\n"
        "The model becomes smoother and lighter computationally, but very short local events may be blurred.\n\n"
        "Typical use:\n"
        "100 Hz is usually a good balance between temporal precision and numerical stability."
    ),
    "resample_method": (
        "Dynamics resampling method\n\n"
        "What it is:\n"
        "Defines how the pitch contour is interpolated onto a uniform time grid.\n\n"
        "Options:\n"
        "• linear: safest default\n"
        "• pchip: shape-preserving and smoother\n"
        "• cubic: smoothest, but may overshoot\n\n"
        "If you choose a smoother method:\n"
        "The contour may look cleaner, but artificial curvature can appear.\n\n"
        "If you choose a more conservative method:\n"
        "The contour stays closer to the original samples, but may look less smooth."
    ),
    "reference_window_s": (
        "Reference-line window (seconds)\n\n"
        "What it is:\n"
        "Controls the time scale used to estimate the slow intended pitch line.\n\n"
        "If you increase it:\n"
        "The reference line follows only broader pitch drift and ignores more local movement. This is useful when you want a slower, more stable pitch center.\n\n"
        "If you decrease it:\n"
        "The reference line follows local pitch-center changes more closely. This may help when the singer intentionally shifts pitch center, but it can also absorb some vibrato-related motion if set too low."
    ),
    "bandpass_low_hz": (
        "Dynamics band-pass low cut (Hz)\n\n"
        "What it is:\n"
        "Lower cutoff used to isolate vibrato modulation after drift removal.\n\n"
        "If you increase it:\n"
        "Slower motion and drift are rejected more aggressively. This can make the vibrato component cleaner, but may remove slower vibrato-like oscillation.\n\n"
        "If you decrease it:\n"
        "More slow variation is retained. This can help when vibrato develops gradually, but may also let drift leak into the vibrato signal."
    ),
    "bandpass_high_hz": (
        "Dynamics band-pass high cut (Hz)\n\n"
        "What it is:\n"
        "Upper cutoff used to isolate vibrato modulation.\n\n"
        "If you increase it:\n"
        "More rapid oscillation is retained, including possible fast irregular motion and noise.\n\n"
        "If you decrease it:\n"
        "Fast oscillations are suppressed more strongly, which can clean the signal, but may remove genuine faster vibrato behavior."
    ),
    "emergence_ratio": (
        "Emergence threshold ratio\n\n"
        "What it is:\n"
        "Defines how large the dynamic extent envelope must become, relative to the stable vibrato core, before vibrato is considered clearly established.\n\n"
        "If you increase it:\n"
        "The software becomes more conservative. Vibrato must become more clearly developed before emergence is marked.\n\n"
        "If you decrease it:\n"
        "The software marks emergence earlier, even for weaker initial modulation.\n\n"
        "Interpretation:\n"
        "Higher values tend to delay VET detection. Lower values tend to detect VET sooner."
    ),
    "stable_extent_tolerance_ratio": (
        "Stable extent tolerance\n\n"
        "What it is:\n"
        "Defines how close local dynamic extent must remain to the stable-region median in order to count as stable.\n\n"
        "If you increase it:\n"
        "The criterion becomes more permissive, so more of the excerpt may be labeled stable.\n\n"
        "If you decrease it:\n"
        "The criterion becomes stricter, so only more tightly controlled extent behavior is considered stable.\n\n"
        "Interpretation:\n"
        "Higher values usually increase stable-duration detection. Lower values usually reduce it."
    ),
    "stable_rate_tolerance_ratio": (
        "Stable rate tolerance\n\n"
        "What it is:\n"
        "Defines how close local dynamic vibrato rate must remain to the stable-region median in order to count as stable.\n\n"
        "If you increase it:\n"
        "The software accepts more rate variation inside the stable phase.\n\n"
        "If you decrease it:\n"
        "The software becomes stricter and requires tighter rate consistency.\n\n"
        "Interpretation:\n"
        "Higher values make steady-state detection easier. Lower values demand more rate control."
    ),
    "min_stable_duration_s": (
        "Minimum stable duration (seconds)\n\n"
        "What it is:\n"
        "Shortest stable interval required before the software accepts a true steady-state vibrato phase.\n\n"
        "If you increase it:\n"
        "The software requires a longer continuous stable interval, so short stable fragments will no longer count as a steady phase.\n\n"
        "If you decrease it:\n"
        "Shorter stable fragments can qualify as steady-state vibrato.\n\n"
        "Interpretation:\n"
        "Higher values are more conservative. Lower values are more permissive."
    ),
    "compute_amplitude_coupling": (
        "Observed RMS-envelope FM/AM coupling\n\n"
        "What it is:\n"
        "When enabled and raw audio is available, this estimates the relationship between "
        "F0 modulation and the RMS amplitude envelope.\n\n"
        "What it measures:\n"
        "The module extracts a short-time RMS amplitude envelope from the audio, isolates "
        "its vibrato-band component, and compares it with the frequency-modulation component "
        "of the vibrato.\n\n"
        "What it adds:\n"
        "It reports whether the observed RMS-envelope modulation is weakly, moderately, "
        "or strongly associated with F0 modulation, including whether the association is "
        "positive or inverse.\n\n"
        "Important limitation:\n"
        "This does not prove active amplitude vibrato. RMS-envelope modulation may reflect "
        "source-level amplitude change, source-filter interaction, vowel or formant changes, "
        "microphone distance, compression, room acoustics, source separation artifacts, or "
        "other recording factors.\n\n"
        "Relationship to the experimental source-filter module:\n"
        "This option is the simpler observed RMS-envelope coupling layer. The separate "
        "Experimental Source-filter AM/FM module is the more cautious research layer that "
        "tries to separate observed AM, predicted filter-related AM, and residual AM.\n\n"
        "If disabled:\n"
        "The dynamic FM analysis still works, but the software will not estimate observed "
        "RMS-envelope FM/AM coupling."
    ),
}


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass
class DynamicPhase:
    """Container describing one interpretable vibrato phase."""

    name: str
    start_idx: int
    end_idx: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    color: str
    confidence: float = np.nan
    notes: str = ""


@dataclass
class VibratoDynamicsResult:
    """Main output container for dynamic vibrato analysis."""

    # Time-aligned signals
    times_uniform: np.ndarray
    pitch_uniform_hz: np.ndarray
    reference_pitch_hz: np.ndarray
    residual_cents: np.ndarray
    vibrato_component_cents: np.ndarray
    dynamic_extent_cents: np.ndarray
    dynamic_rate_hz: np.ndarray
    dynamic_rfc_cents_per_s: np.ndarray
    dynamic_abs_rfc_cents_per_s: np.ndarray
    modulation_energy: np.ndarray
    stability_score: np.ndarray
    stable_mask: np.ndarray

    # Phase-sensitive vibrato data
    vibrato_phase_rad: Optional[np.ndarray] = None
    vibrato_phase_wrapped_rad: Optional[np.ndarray] = None
    instantaneous_rate_raw_hz: Optional[np.ndarray] = None
    initial_phase_rad: float = np.nan
    initial_phase_degrees: float = np.nan
    initial_polarity: str = "not_available"
    # This is specifically phase-slip continuity, not a global dynamic
    # regularity score.
    phase_continuity_index: float = np.nan
    phase_slip_continuity_index: float = np.nan
    phase_slip_count: int = 0
    phase_slip_rate_per_s: float = np.nan
    phase_slip_fraction: float = np.nan

    # Combined descriptor: phase-slip continuity + dynamic stability +
    # fragmentation. This is more conservative than phase-slip continuity alone.
    phase_dynamic_continuity_index: float = np.nan
    phase_dynamic_continuity_label: str = "not_available"

    # Upper/lower excursion symmetry around the de-drifted vibrato midline
    upper_excursion_mean_cents: float = np.nan
    lower_excursion_mean_cents: float = np.nan
    excursion_asymmetry_percent: float = np.nan
    excursion_balance_label: str = "not_available"

    # Optional amplitude-coupling data
    amplitude_rms_db: Optional[np.ndarray] = None
    amplitude_component_db: Optional[np.ndarray] = None
    amplitude_coupling_r: float = np.nan
    amplitude_coupling_lag_s: float = np.nan
    amplitude_coupling_label: str = "not_available"
    amfm_phase_lag_rad: float = np.nan
    amfm_phase_lag_degrees: float = np.nan
    amfm_phase_locking_value: float = np.nan
    amfm_phase_stability_label: str = "not_available"

    # Excerpt understanding
    excerpt_kind: str = "uncertain"
    onset_present: bool = False
    offset_present: bool = False
    boundary_caution: str = ""

    # Raw candidate times before validation
    onset_candidate_time_s: float = np.nan
    release_candidate_time_s: float = np.nan

    # Key event times
    vibrato_emergence_time_s: float = np.nan
    onset_stabilization_time_s: float = np.nan
    steady_start_time_s: float = np.nan
    steady_end_time_s: float = np.nan
    release_start_time_s: float = np.nan
    release_end_time_s: float = np.nan
    release_destabilization_time_s: float = np.nan

    # Descriptive summary metrics
    stable_mean_rate_hz: float = np.nan
    stable_mean_extent_cents: float = np.nan
    stable_cv_rate_percent: float = np.nan
    stable_cv_extent_percent: float = np.nan
    stable_rate_sd_hz: float = np.nan
    stable_extent_sd_cents: float = np.nan
    drift_rate_cents_per_s: float = np.nan
    fragmentation_index: float = np.nan
    stability_index: float = np.nan
    dynamic_range_extent_cents: float = np.nan
    dynamic_range_rate_hz: float = np.nan
    stable_mean_abs_rfc_cents_per_s: float = np.nan
    stable_peak_abs_rfc_cents_per_s: float = np.nan
    stable_cv_rfc_percent: float = np.nan
    stable_rise_mean_rfc_cents_per_s: float = np.nan
    stable_fall_mean_rfc_cents_per_s: float = np.nan
    stable_rfc_symmetry_percent: float = np.nan

    # Pedagogical interpretation
    dynamic_label: str = "undetermined"
    teacher_feedback_lines: List[str] = field(default_factory=list)
    technical_notes: List[str] = field(default_factory=list)

    # Phase timeline
    phases: List[DynamicPhase] = field(default_factory=list)

    # VibratoScope 2.2.0 additions
    definitions_version: str = "2.1"
    # False when the core half-extent is below min_vibrato_half_extent_cents.
    vibrato_detected: bool = True
    core_rate_hz: float = np.nan
    core_extent_cents: float = np.nan
    # Half-extent below which a sample is treated as having no vibrato.
    presence_threshold_cents: float = np.nan
    # Mean half peak-to-peak extent of the cycles of the stable region.
    stable_half_peak_to_peak_extent_cents: float = np.nan
    # Share of the analysed samples without / with vibrato (0-1).
    straight_tone_share: float = np.nan
    vibrato_present_share: float = np.nan
    # Breaks of the vibrato (no vibrato or unvoiced) inside the vibrato span.
    interruption_count: int = 0
    # Time set to NaN at each end of every voiced segment in the dynamic tracks.
    edge_trim_s: float = np.nan
    # Median hop of the pitch frames given to the module.
    input_hop_s: float = np.nan


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

_PHASE_COLORS: Dict[str, str] = {
    "pre_vibrato": "#6c757d",
    "onset_build": "#f77f00",
    "steady": "#2a9d8f",
    "release": "#9b5de5",
    "post_vibrato": "#adb5bd",
    "fragmented": "#e63946",
    "partial_active": "#457b9d",
    "interrupted": "#b5651d",
    "no_vibrato": "#6c757d",
    "not_analyzed": "#343a40",
}


def _as_float_array(x) -> np.ndarray:
    """Convert input to a 1D float array."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _mad(x: np.ndarray) -> float:
    """Median absolute deviation with NaN safety."""
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def _nan_interp_1d(x: np.ndarray) -> np.ndarray:
    """
    Linearly interpolate NaNs in a 1D vector.

    Leading and trailing NaNs are filled using the nearest valid value.
    This is used only for internal filtering steps. The original NaN pattern
    is restored afterwards when appropriate.
    """
    x = _as_float_array(x).copy()
    n = x.size
    if n == 0:
        return x

    valid = np.isfinite(x)
    if not np.any(valid):
        return x

    idx = np.arange(n)
    x[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
    return x


def _window_samples_from_ms(window_ms: float, fs: float, force_odd: bool = True, minimum: int = 3) -> int:
    """Convert milliseconds to a window length in samples."""
    n = int(round((float(window_ms) / 1000.0) * float(fs)))
    n = max(int(minimum), n)
    if force_odd and n % 2 == 0:
        n += 1
    return n


def _window_samples_from_s(window_s: float, fs: float, force_odd: bool = True, minimum: int = 3) -> int:
    """Convert seconds to a window length in samples."""
    n = int(round(float(window_s) * float(fs)))
    n = max(int(minimum), n)
    if force_odd and n % 2 == 0:
        n += 1
    return n


def _rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling median using pandas for clarity and NaN tolerance."""
    x = _as_float_array(x)
    if x.size == 0:
        return x.copy()
    s = pd.Series(x)
    return s.rolling(window=window, center=True, min_periods=1).median().to_numpy(dtype=float)


def _safe_savgol(x: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    """Safely apply Savitzky-Golay smoothing to a 1D array."""
    x = _as_float_array(x)
    if x.size < 3:
        return x.copy()

    window_length = int(window_length)
    polyorder = int(polyorder)

    if window_length <= polyorder:
        window_length = polyorder + 2
    if window_length % 2 == 0:
        window_length += 1
    if window_length > x.size:
        window_length = x.size if x.size % 2 == 1 else max(3, x.size - 1)
    if window_length <= polyorder or window_length < 3:
        return x.copy()

    nan_mask = ~np.isfinite(x)
    x_fill = _nan_interp_1d(x)
    try:
        y = savgol_filter(x_fill, window_length=window_length, polyorder=polyorder, mode="interp")
    except Exception:
        y = x_fill.copy()
    y[nan_mask] = np.nan
    return y


def _resample_to_uniform_time(
    times: np.ndarray,
    values: np.ndarray,
    new_sr: float,
    method: str = "linear",
    max_gap_s: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Resample a contour to a uniform time grid.

    Supported interpolation methods:
    - linear
    - pchip
    - cubic

    ``max_gap_s`` (VibratoScope 2.2.0): when given, grid samples that fall
    inside a gap between input frames longer than max(max_gap_s, 2.5 x the
    median frame hop) are NaN instead of interpolated, so an unvoiced gap is
    not turned into a straight pitch line.  None keeps the 2.1.x behaviour
    (every gap is bridged).
    """
    times = _as_float_array(times)
    values = _as_float_array(values)

    valid = np.isfinite(times) & np.isfinite(values)
    if np.sum(valid) < 2:
        return None, None

    t = times[valid]
    v = values[valid]
    order = np.argsort(t)
    t = t[order]
    v = v[order]

    # Remove duplicate time stamps.
    keep = np.ones_like(t, dtype=bool)
    keep[1:] = np.diff(t) > 0
    t = t[keep]
    v = v[keep]

    if t.size < 2:
        return None, None

    t_min = float(t[0])
    t_max = float(t[-1])
    if t_max <= t_min:
        return None, None

    t_uniform = make_uniform_time_grid(t_min, t_max, new_sr)
    if t_uniform.size < 2:
        return None, None
    method = str(method).strip().lower()

    if method == "pchip":
        interp = PchipInterpolator(t, v, extrapolate=False)
        y_uniform = interp(t_uniform)
    elif method == "cubic":
        kind = "cubic" if t.size >= 4 else "linear"
        interp = interp1d(t, v, kind=kind, bounds_error=False, fill_value=np.nan)
        y_uniform = interp(t_uniform)
    else:
        interp = interp1d(t, v, kind="linear", bounds_error=False, fill_value=np.nan)
        y_uniform = interp(t_uniform)

    y_uniform = np.asarray(y_uniform, dtype=float)
    if max_gap_s is not None and t.size >= 2:
        steps = np.diff(t)
        limit = max(float(max_gap_s), 2.5 * float(np.median(steps)))
        for i in np.flatnonzero(steps > limit):
            y_uniform[(t_uniform > t[i] + 1e-9) & (t_uniform < t[i + 1] - 1e-9)] = np.nan

    return t_uniform, y_uniform


def _butter_filter(
    x: np.ndarray,
    fs: float,
    cutoff: float | Tuple[float, float],
    kind: str,
    order: int,
    preserve_nans: bool = True,
) -> np.ndarray:
    """
    Generic Butterworth filter with NaN-safe preprocessing.

    Parameters
    ----------
    x : np.ndarray
        Input series.
    fs : float
        Sampling frequency.
    cutoff : float or tuple
        Cutoff frequency / frequencies.
    kind : str
        'low' or 'band'.
    order : int
        Filter order.
    """
    x = _as_float_array(x)
    if x.size < 5:
        return x.copy()

    nan_mask = ~np.isfinite(x)
    x_fill = _nan_interp_1d(x)
    nyq = 0.5 * float(fs)

    try:
        if kind == "low":
            wn = np.clip(float(cutoff) / nyq, 1e-6, 0.999999)
            b, a = butter(int(order), wn, btype="low")
        elif kind == "band":
            low, high = cutoff
            low = np.clip(float(low) / nyq, 1e-6, 0.999999)
            high = np.clip(float(high) / nyq, low + 1e-6, 0.999999)
            b, a = butter(int(order), [low, high], btype="band")
        else:
            raise ValueError("kind must be 'low' or 'band'")

        padlen = 3 * (max(len(a), len(b)) - 1)
        if x_fill.size <= padlen:
            y = filtfilt(b, a, x_fill, method="gust")
        else:
            y = filtfilt(b, a, x_fill, padlen=padlen)
    except Exception:
        y = x_fill.copy()

    if preserve_nans:
        y[nan_mask] = np.nan
    return np.asarray(y, dtype=float)


def _normalize_01(x: np.ndarray) -> np.ndarray:
    """
    Normalize a non-negative modulation envelope to 0-1 robustly.

    The previous min-max normalization used the absolute maximum of the
    dynamic-extent track. Short boundary transients could therefore dominate
    the scale and push an otherwise constant interior vibrato below the active
    threshold used by the stable-state detector.

    A robust upper reference (75th percentile) keeps the stable interior near
    1.0 while still allowing genuine low-amplitude onset/release regions to
    remain below the activity threshold. Values above the reference are clipped
    to 1.0, so isolated edge overshoots cannot rescale the whole excerpt.
    """
    x = _as_float_array(x)
    out = np.full_like(x, np.nan, dtype=float)
    valid = np.isfinite(x)
    if not np.any(valid):
        return out

    x_valid = np.maximum(x[valid], 0.0)
    reference = float(np.nanpercentile(x_valid, 75.0))

    if not np.isfinite(reference) or reference <= np.finfo(float).eps:
        reference = float(np.nanmedian(x_valid))
    if not np.isfinite(reference) or reference <= np.finfo(float).eps:
        reference = float(np.nanmax(x_valid))
    if not np.isfinite(reference) or reference <= np.finfo(float).eps:
        out[valid] = 0.0
        return out

    out[valid] = np.clip(x_valid / reference, 0.0, 1.0)
    return out


def _contiguous_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """
    Return inclusive contiguous True runs as (start_idx, end_idx).
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []

    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, value in enumerate(mask):
        if value and not in_run:
            start = i
            in_run = True
        elif not value and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, mask.size - 1))
    return runs


def _merge_short_false_gaps(mask: np.ndarray, max_gap_samples: int) -> np.ndarray:
    """
    Fill short False gaps inside an otherwise active mask.
    """
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.size == 0 or max_gap_samples <= 0:
        return mask

    false_runs = _contiguous_true_runs(~mask)
    for s, e in false_runs:
        if s > 0 and e < mask.size - 1:
            if (e - s + 1) <= max_gap_samples:
                mask[s:e + 1] = True
    return mask


def _remove_short_true_runs(mask: np.ndarray, min_run_samples: int) -> np.ndarray:
    """
    Remove short True runs from a boolean mask.
    """
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.size == 0:
        return mask
    for s, e in _contiguous_true_runs(mask):
        if (e - s + 1) < min_run_samples:
            mask[s:e + 1] = False
    return mask


def _cv_percent(x: np.ndarray) -> float:
    """Coefficient of variation in percent."""
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    mean_val = np.mean(x)
    if mean_val == 0:
        return np.nan
    return float(np.std(x, ddof=1) / mean_val * 100.0)


def _pearsonr_safe(x: np.ndarray, y: np.ndarray) -> float:
    """Safe Pearson correlation."""
    x = _as_float_array(x)
    y = _as_float_array(y)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return np.nan
    xv = x[valid]
    yv = y[valid]
    sx = np.std(xv, ddof=0)
    sy = np.std(yv, ddof=0)
    if sx <= 0 or sy <= 0:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _wrap_to_pi(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """
    Wrap radians to the interval [-pi, pi].

    This is used for phase-difference calculations where the circular nature of
    phase must be preserved.
    """
    return (np.asarray(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi


def _count_true_runs(mask: np.ndarray) -> int:
    """Count contiguous True runs in a boolean vector."""
    return len(_contiguous_true_runs(np.asarray(mask, dtype=bool)))


def _phase_label_from_plv(plv: float) -> str:
    """
    Convert phase-locking value to a descriptive label.

    PLV close to 1 means the FM and AM phase relation is stable. PLV close to 0
    means their phase relation changes substantially over time.
    """
    if not np.isfinite(plv):
        return "not_available"
    if plv >= 0.70:
        return "highly_stable"
    if plv >= 0.40:
        return "moderately_stable"
    return "weak_or_variable"

def _label_fmam_correlation(r: float) -> str:
    """
    Label the linear FM-AM relationship.

    This is different from AM/FM phase locking:
    - FM-AM correlation asks whether pitch and amplitude modulation rise/fall
      together linearly.
    - AM/FM phase locking asks whether their phase relationship is stable.
    """
    if not np.isfinite(r):
        return "not_available"

    abs_r = abs(float(r))
    direction = "positive" if r >= 0 else "inverse"

    if abs_r >= 0.65:
        strength = "strong"
    elif abs_r >= 0.35:
        strength = "moderate"
    else:
        strength = "weak"

    return f"{strength}_{direction}_correlation"


def _compute_initial_phase_and_polarity_legacy(
    times_uniform: np.ndarray,
    vibrato_component: np.ndarray,
    phase_unwrapped_rad: np.ndarray,
    dynamic_rfc_cents_per_s: np.ndarray,
    modulation_energy: np.ndarray,
    onset_idx: Optional[int],
    fs: float,
    window_s: float = 0.08,
    active_energy_threshold: float = 0.20,
) -> Dict[str, float | str]:
    """
    Estimate the initial vibrato phase and first movement direction.

    The initial polarity is based on the local slope of the de-drifted vibrato
    component near the detected vibrato emergence. If a validated onset is not
    available, the first active modulation point is used instead.

    Returned polarity labels:
    - upward: the first clear modulation movement is rising
    - downward: the first clear modulation movement is falling
    - uncertain: the first movement is too small or ambiguous
    - not_available: insufficient data
    """
    t = _as_float_array(times_uniform)
    x = _as_float_array(vibrato_component)
    phase = _as_float_array(phase_unwrapped_rad)
    rfc = _as_float_array(dynamic_rfc_cents_per_s)
    energy = _as_float_array(modulation_energy)

    n = min(t.size, x.size, phase.size, rfc.size, energy.size)
    if n < 5:
        return {
            "initial_phase_rad": np.nan,
            "initial_phase_degrees": np.nan,
            "initial_polarity": "not_available",
        }

    t = t[:n]
    x = x[:n]
    phase = phase[:n]
    rfc = rfc[:n]
    energy = energy[:n]

    valid = np.isfinite(x) & np.isfinite(phase)
    active = valid & np.isfinite(energy) & (energy >= float(active_energy_threshold))

    if onset_idx is not None and 0 <= int(onset_idx) < n:
        idx0 = int(onset_idx)
    elif np.any(active):
        idx0 = int(np.flatnonzero(active)[0])
    elif np.any(valid):
        idx0 = int(np.flatnonzero(valid)[0])
    else:
        return {
            "initial_phase_rad": np.nan,
            "initial_phase_degrees": np.nan,
            "initial_polarity": "not_available",
        }

    idx0 = int(np.clip(idx0, 0, n - 1))
    w = max(3, int(round(float(window_s) * float(fs))))
    idx1 = min(n, idx0 + w)

    if idx1 <= idx0 + 1:
        return {
            "initial_phase_rad": float(_wrap_to_pi(phase[idx0])) if np.isfinite(phase[idx0]) else np.nan,
            "initial_phase_degrees": float(np.degrees(_wrap_to_pi(phase[idx0]))) if np.isfinite(phase[idx0]) else np.nan,
            "initial_polarity": "uncertain",
        }

    local_rfc = rfc[idx0:idx1]
    local_rfc = local_rfc[np.isfinite(local_rfc)]

    if local_rfc.size >= 2:
        local_slope = float(np.nanmedian(local_rfc))
    else:
        # Fallback: estimate slope from the component itself.
        xx = x[idx0:idx1]
        tt = t[idx0:idx1]
        valid_local = np.isfinite(xx) & np.isfinite(tt)
        if np.sum(valid_local) >= 2 and tt[valid_local][-1] > tt[valid_local][0]:
            local_slope = float((xx[valid_local][-1] - xx[valid_local][0]) / (tt[valid_local][-1] - tt[valid_local][0]))
        else:
            local_slope = np.nan

    rfc_abs = np.abs(rfc[np.isfinite(rfc)])
    slope_threshold = 3.0
    if rfc_abs.size >= 5:
        slope_threshold = max(3.0, 0.05 * float(np.nanpercentile(rfc_abs, 75)))

    if not np.isfinite(local_slope):
        polarity = "not_available"
    elif local_slope > slope_threshold:
        polarity = "upward"
    elif local_slope < -slope_threshold:
        polarity = "downward"
    else:
        polarity = "uncertain"

    initial_phase = float(_wrap_to_pi(phase[idx0])) if np.isfinite(phase[idx0]) else np.nan
    return {
        "initial_phase_rad": initial_phase,
        "initial_phase_degrees": float(np.degrees(initial_phase)) if np.isfinite(initial_phase) else np.nan,
        "initial_polarity": polarity,
    }


def _compute_phase_continuity_metrics(
    phase_unwrapped_rad: np.ndarray,
    instantaneous_rate_raw_hz: np.ndarray,
    dynamic_rate_hz: np.ndarray,
    modulation_energy: np.ndarray,
    times_uniform: np.ndarray,
    fs: float,
    active_energy_threshold: float = 0.20,
    slip_abs_hz: float = 2.0,
    slip_relative_deviation: float = 0.50,
) -> Dict[str, float | int]:
    """
    Quantify phase-slip continuity by comparing raw instantaneous rate with the
    smoothed dynamic rate.

    Important:
    This is not a global vibrato stability score. A vibrato can have high
    phase-slip continuity and still be dynamically fragmented if rate, extent,
    or stable-region organization are unstable.

    Large local disagreements are treated as phase-slip candidates. This is not
    a physiological claim; it is an acoustic descriptor of abrupt phase/rate
    instability in the vibrato component.
    """
    phase = _as_float_array(phase_unwrapped_rad)
    raw_rate = _as_float_array(instantaneous_rate_raw_hz)
    smooth_rate = _as_float_array(dynamic_rate_hz)
    energy = _as_float_array(modulation_energy)
    t = _as_float_array(times_uniform)

    n = min(phase.size, raw_rate.size, smooth_rate.size, energy.size, t.size)
    if n < 5:
        return {
            "phase_continuity_index": np.nan,
            "phase_slip_continuity_index": np.nan,
            "phase_slip_count": 0,
            "phase_slip_rate_per_s": np.nan,
            "phase_slip_fraction": np.nan,
        }

    phase = phase[:n]
    raw_rate = raw_rate[:n]
    smooth_rate = smooth_rate[:n]
    energy = energy[:n]
    t = t[:n]

    valid = (
        np.isfinite(phase)
        & np.isfinite(raw_rate)
        & np.isfinite(smooth_rate)
        & np.isfinite(energy)
        & (energy >= float(active_energy_threshold))
    )

    if np.sum(valid) < 5:
        return {
            "phase_continuity_index": np.nan,
            "phase_slip_continuity_index": np.nan,
            "phase_slip_count": 0,
            "phase_slip_rate_per_s": np.nan,
            "phase_slip_fraction": np.nan,
        }

    abs_dev = np.abs(raw_rate - smooth_rate)
    local_threshold = np.maximum(float(slip_abs_hz), float(slip_relative_deviation) * np.maximum(np.abs(smooth_rate), 1e-6))

    slip_mask = np.zeros(n, dtype=bool)
    slip_mask[valid] = abs_dev[valid] > local_threshold[valid]

    slip_count = _count_true_runs(slip_mask)
    slip_fraction = float(np.sum(slip_mask) / max(1, np.sum(valid)))

    rel_dev = abs_dev[valid] / np.maximum(np.abs(smooth_rate[valid]), 1e-6)
    median_rel_dev = float(np.nanmedian(rel_dev)) if rel_dev.size else np.nan

    continuity_loss = 0.0
    if np.isfinite(slip_fraction):
        continuity_loss += 0.70 * np.clip(slip_fraction / 0.20, 0.0, 1.0)
    if np.isfinite(median_rel_dev):
        continuity_loss += 0.30 * np.clip(median_rel_dev / max(float(slip_relative_deviation), 1e-6), 0.0, 1.0)

    continuity_index = float(np.clip((1.0 - continuity_loss) * 100.0, 0.0, 100.0))

    valid_times = t[valid]
    if valid_times.size >= 2 and valid_times[-1] > valid_times[0]:
        slip_rate = float(slip_count / (valid_times[-1] - valid_times[0]))
    else:
        slip_rate = np.nan

    return {
        "phase_continuity_index": continuity_index,
        "phase_slip_continuity_index": continuity_index,
        "phase_slip_count": int(slip_count),
        "phase_slip_rate_per_s": slip_rate,
        "phase_slip_fraction": slip_fraction,
    }

def _label_phase_dynamic_continuity(index: float) -> str:
    """
    Label the combined phase-dynamic continuity score.

    This label is more conservative than phase-slip continuity alone because it
    also considers dynamic stability and fragmentation.
    """
    if not np.isfinite(index):
        return "not_available"
    if index >= 80:
        return "high_phase_dynamic_continuity"
    if index >= 65:
        return "moderate_phase_dynamic_continuity"
    if index >= 50:
        return "low_to_moderate_phase_dynamic_continuity"
    return "low_phase_dynamic_continuity"


def _compute_phase_dynamic_continuity(
    phase_slip_continuity_index: float,
    stability_index: float,
    fragmentation_index: float,
    weight_phase_slip: float = 0.50,
    weight_stability: float = 0.30,
    weight_fragmentation: float = 0.20,
) -> Tuple[float, str]:
    """
    Combine phase-slip behavior with dynamic stability and fragmentation.

    Why this exists:
    - Phase-slip continuity can be high even when the ROI is dynamically
      fragmented.
    - This combined index prevents the report from implying that a vibrato is
      globally continuous just because no abrupt phase slips were detected.

    Higher values mean better phase-dynamic organization in the selected ROI.
    """
    components = []
    weights = []

    if np.isfinite(phase_slip_continuity_index):
        components.append(float(np.clip(phase_slip_continuity_index, 0.0, 100.0)))
        weights.append(max(0.0, float(weight_phase_slip)))

    if np.isfinite(stability_index):
        components.append(float(np.clip(stability_index, 0.0, 100.0)))
        weights.append(max(0.0, float(weight_stability)))

    if np.isfinite(fragmentation_index):
        fragmentation_term = 100.0 - float(np.clip(fragmentation_index, 0.0, 100.0))
        components.append(fragmentation_term)
        weights.append(max(0.0, float(weight_fragmentation)))

    if not components:
        return np.nan, "not_available"

    weights_arr = np.asarray(weights, dtype=float)
    values_arr = np.asarray(components, dtype=float)

    if np.sum(weights_arr) <= 0:
        score = float(np.nanmean(values_arr))
    else:
        score = float(np.average(values_arr, weights=weights_arr))

    score = float(np.clip(score, 0.0, 100.0))
    return score, _label_phase_dynamic_continuity(score)

def _compute_excursion_asymmetry_metrics(
    vibrato_component: np.ndarray,
    stable_mask: Optional[np.ndarray],
    modulation_energy: np.ndarray,
    fs: float,
    min_prominence_cents: float = 3.0,
    balance_threshold_percent: float = 10.0,
    active_energy_threshold: float = 0.20,
) -> Dict[str, float | str]:
    """
    Measure whether the vibrato excursion is balanced around the local midline.

    The vibrato component is already expressed in cents around a de-drifted
    reference line. Positive peaks represent upward excursions and negative
    troughs represent downward excursions.
    """
    x = _as_float_array(vibrato_component)
    energy = _as_float_array(modulation_energy)
    n = min(x.size, energy.size)
    if n < 5:
        return {
            "upper_excursion_mean_cents": np.nan,
            "lower_excursion_mean_cents": np.nan,
            "excursion_asymmetry_percent": np.nan,
            "excursion_balance_label": "not_available",
        }

    x = x[:n]
    energy = energy[:n]
    valid = np.isfinite(x)

    if stable_mask is not None and len(stable_mask) >= n and np.any(np.asarray(stable_mask[:n], dtype=bool)):
        region = np.asarray(stable_mask[:n], dtype=bool) & valid
    else:
        region = valid & np.isfinite(energy) & (energy >= float(active_energy_threshold))

    if np.sum(region) < 5:
        region = valid

    x_fill = _nan_interp_1d(x)
    min_distance = max(1, int(round(float(fs) / 15.0)))

    try:
        peaks, _ = find_peaks(x_fill, prominence=float(min_prominence_cents), distance=min_distance)
        troughs, _ = find_peaks(-x_fill, prominence=float(min_prominence_cents), distance=min_distance)
    except Exception:
        peaks = np.array([], dtype=int)
        troughs = np.array([], dtype=int)

    peaks = np.asarray([p for p in peaks if p < n and region[p] and np.isfinite(x[p]) and x[p] > 0], dtype=int)
    troughs = np.asarray([tr for tr in troughs if tr < n and region[tr] and np.isfinite(x[tr]) and x[tr] < 0], dtype=int)

    upper = x[peaks] if peaks.size else np.array([], dtype=float)
    lower = np.abs(x[troughs]) if troughs.size else np.array([], dtype=float)

    # Fallback when peak detection is too conservative.
    if upper.size == 0:
        positive = x[region & (x > 0)]
        if positive.size > 0:
            upper = np.array([np.nanpercentile(positive, 90)], dtype=float)
    if lower.size == 0:
        negative = np.abs(x[region & (x < 0)])
        if negative.size > 0:
            lower = np.array([np.nanpercentile(negative, 90)], dtype=float)

    upper_mean = float(np.nanmean(upper)) if upper.size > 0 else np.nan
    lower_mean = float(np.nanmean(lower)) if lower.size > 0 else np.nan

    if np.isfinite(upper_mean) and np.isfinite(lower_mean) and (upper_mean + lower_mean) > 0:
        asym = float(100.0 * (upper_mean - lower_mean) / (upper_mean + lower_mean))
    else:
        asym = np.nan

    if not np.isfinite(asym):
        label = "not_available"
    elif abs(asym) <= float(balance_threshold_percent):
        label = "balanced"
    elif asym > 0:
        label = "upward_dominant"
    else:
        label = "downward_dominant"

    return {
        "upper_excursion_mean_cents": upper_mean,
        "lower_excursion_mean_cents": lower_mean,
        "excursion_asymmetry_percent": asym,
        "excursion_balance_label": label,
    }


def _compute_amfm_phase_metrics(
    fm_component: Optional[np.ndarray],
    am_component: Optional[np.ndarray],
    modulation_energy: np.ndarray,
    active_energy_threshold: float = 0.20,
) -> Dict[str, float | str]:
    """
    Estimate phase coupling between frequency modulation (FM) and amplitude
    modulation (AM).

    The output is complementary to the existing Pearson correlation and lag.
    It asks whether the phase relationship itself is stable over the selected
    vibrato event.
    """
    if fm_component is None or am_component is None:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }

    fm = _as_float_array(fm_component)
    am = _as_float_array(am_component)
    energy = _as_float_array(modulation_energy)

    n = min(fm.size, am.size, energy.size)
    if n < 10:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }

    fm = fm[:n]
    am = am[:n]
    energy = energy[:n]

    valid = np.isfinite(fm) & np.isfinite(am) & np.isfinite(energy) & (energy >= float(active_energy_threshold))
    if np.sum(valid) < 10:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }

    fm_phase = np.angle(hilbert(_nan_interp_1d(fm)))
    am_phase = np.angle(hilbert(_nan_interp_1d(am)))

    phase_diff = _wrap_to_pi(fm_phase - am_phase)
    z = np.exp(1j * phase_diff[valid])
    mean_vector = np.mean(z)

    lag_rad = float(np.angle(mean_vector))
    plv = float(np.abs(mean_vector))
    return {
        "amfm_phase_lag_rad": lag_rad,
        "amfm_phase_lag_degrees": float(np.degrees(lag_rad)),
        "amfm_phase_locking_value": plv,
        "amfm_phase_stability_label": _phase_label_from_plv(plv),
    }


# -----------------------------------------------------------------------------
# Signal preparation
# -----------------------------------------------------------------------------


def hz_to_cents_relative_to_reference(pitch_hz: np.ndarray, ref_hz: np.ndarray) -> np.ndarray:
    """
    Convert pitch to cents relative to a time-varying reference pitch line.

    This is one of the central differences between this module and a simple
    fixed-reference average approach: the intended pitch can drift slowly over
    time, and the vibrato modulation is analyzed relative to that slow baseline.
    """
    pitch_hz = _as_float_array(pitch_hz)
    ref_hz = _as_float_array(ref_hz)
    if pitch_hz.size != ref_hz.size:
        raise ValueError("pitch_hz and ref_hz must have the same length")

    out = np.full_like(pitch_hz, np.nan, dtype=float)
    valid = np.isfinite(pitch_hz) & np.isfinite(ref_hz) & (pitch_hz > 0) & (ref_hz > 0)
    out[valid] = 1200.0 * np.log2(pitch_hz[valid] / ref_hz[valid])
    return out


def estimate_reference_pitch_line(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    fs: float = 100.0,
    reference_window_s: float = 0.45,
    reference_method: str = "lowpass",
    reference_lowpass_cutoff_hz: Optional[float] = None,
    reference_lowpass_order: int = 4,
    reference_savgol_ms: float = 251.0,
    reference_savgol_polyorder: int = 2,
    resample_method: str = "linear",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate a slow intended-pitch line from one pitch contour.

    Method
    ------
    1. Resample pitch to a uniform grid.
    2. Work in log-frequency space to preserve musical proportionality.
    3. Estimate the slow reference with a zero-phase low-pass filter by
       default.  A legacy rolling-median mode remains available explicitly.
    4. Apply a light Savitzky-Golay smoother so the reference line remains
       visually clean and differentiable.

    Returns
    -------
    times_uniform, pitch_uniform_hz, reference_pitch_hz
    """
    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)

    t_uniform, f0_uniform = _resample_to_uniform_time(times, pitch_hz, new_sr=fs, method=resample_method)
    if t_uniform is None or f0_uniform is None:
        raise ValueError("Could not build a uniform pitch contour for dynamics analysis.")

    f0_uniform = _as_float_array(f0_uniform)
    valid = np.isfinite(f0_uniform) & (f0_uniform > 0)
    if np.sum(valid) < 3:
        raise ValueError("Too few valid pitch values are available for dynamics analysis.")

    log2_f0 = np.full_like(f0_uniform, np.nan, dtype=float)
    log2_f0[valid] = np.log2(f0_uniform[valid])

    reference_method = str(reference_method).strip().lower()
    if reference_method == "rolling_median":
        med_window = _window_samples_from_s(reference_window_s, fs=fs, force_odd=True, minimum=5)
        log2_ref = _rolling_nanmedian(log2_f0, med_window)
    else:
        # A zero-phase low-pass reference avoids the rate-dependent amplitude
        # distortion produced by a rolling median whose window spans a
        # non-integer number of vibrato cycles.
        cutoff = reference_lowpass_cutoff_hz
        if cutoff is None or not np.isfinite(float(cutoff)) or float(cutoff) <= 0:
            cutoff = min(1.5, max(0.25, 0.5 / max(float(reference_window_s), 1e-6)))
        log2_ref = _butter_filter(
            log2_f0,
            fs=fs,
            cutoff=float(cutoff),
            kind="low",
            order=int(reference_lowpass_order),
            preserve_nans=True,
        )

    sg_window = _window_samples_from_ms(reference_savgol_ms, fs=fs, force_odd=True, minimum=5)
    log2_ref = _safe_savgol(log2_ref, window_length=sg_window, polyorder=int(reference_savgol_polyorder))

    ref_hz = np.full_like(log2_ref, np.nan, dtype=float)
    valid_ref = np.isfinite(log2_ref)
    ref_hz[valid_ref] = 2.0 ** log2_ref[valid_ref]

    return t_uniform, f0_uniform, ref_hz


def compute_amplitude_envelope_db(
    audio_signal: np.ndarray,
    sr: float,
    target_times: np.ndarray,
    window_ms: float = 40.0,
    floor_db: float = -120.0,
) -> np.ndarray:
    """
    Compute an RMS amplitude envelope in dB and sample it on `target_times`.

    The resulting series can optionally be analyzed in parallel with pitch
    modulation to estimate FM-AM coupling.
    """
    audio_signal = _as_float_array(audio_signal)
    target_times = _as_float_array(target_times)

    if audio_signal.size == 0 or target_times.size == 0:
        return np.array([], dtype=float)

    sr = float(sr)
    half_window = int(round((window_ms / 1000.0) * sr / 2.0))
    half_window = max(1, half_window)

    rms_values = np.full(target_times.shape, np.nan, dtype=float)
    for i, t in enumerate(target_times):
        center = int(round(float(t) * sr))
        start = max(0, center - half_window)
        end = min(audio_signal.size, center + half_window)
        if end <= start:
            continue
        segment = audio_signal[start:end]
        if segment.size == 0:
            continue
        rms = np.sqrt(np.mean(segment.astype(float) ** 2))
        db = 20.0 * np.log10(max(rms, 1e-12))
        rms_values[i] = max(db, float(floor_db))

    return rms_values


def _fir_gain_at_frequencies(coefficients: np.ndarray, frequencies_hz: np.ndarray, fs: float) -> np.ndarray:
    """Magnitude response of FIR coefficients at selected frequencies."""
    coeff = np.asarray(coefficients, dtype=float).ravel()
    f = np.asarray(frequencies_hz, dtype=float)
    if coeff.size == 0:
        return np.ones_like(f, dtype=float)
    omega = 2.0 * np.pi * np.clip(f, 0.0, 0.499999 * fs) / float(fs)
    n = np.arange(coeff.size, dtype=float)
    response = np.exp(-1j * np.outer(omega, n)) @ coeff
    return np.abs(response)


def _dynamic_extent_preprocessing_gain(
    frequencies_hz: np.ndarray,
    fs: float,
    opts: Dict[str, float | str | bool],
    n_samples: Optional[int] = None,
    input_hop_s: Optional[float] = None,
) -> np.ndarray:
    """Return the known amplitude gain of the linear preprocessing chain.

    ``input_hop_s`` (2.2.0): hop of the pitch frames; when given, the gain of
    their linear interpolation onto the analysis grid is included.

    ``filtfilt`` applies the IIR magnitude response twice.  The slow reference
    line is subtracted before the vibrato band-pass, and both reference and
    vibrato components are Savitzky-Golay smoothed.  Compensating this known
    response makes Dynamic Extent comparable across modulation rates while
    retaining the filtered contour for robust phase/rate tracking.
    """
    f = np.asarray(frequencies_hz, dtype=float)
    f_eval = np.clip(np.abs(f), 1e-6, 0.499999 * float(fs))
    omega = 2.0 * np.pi * f_eval / float(fs)

    def effective_window(window: int, polyorder: int) -> int:
        window = int(window)
        if n_samples is not None and int(n_samples) >= 3 and window > int(n_samples):
            window = int(n_samples) if int(n_samples) % 2 == 1 else int(n_samples) - 1
        if window <= int(polyorder):
            window = int(polyorder) + 2
            if window % 2 == 0:
                window += 1
        return max(3, window)

    reference_method = str(opts.get("reference_method", "lowpass")).strip().lower()
    if reference_method == "lowpass":
        cutoff = float(opts.get("reference_lowpass_cutoff_hz", 0.0))
        if not np.isfinite(cutoff) or cutoff <= 0:
            cutoff = min(1.5, max(0.25, 0.5 / max(float(opts["reference_window_s"]), 1e-6)))
        b_ref, a_ref = butter(
            int(opts.get("reference_lowpass_order", 4)),
            np.clip(cutoff / (0.5 * fs), 1e-6, 0.999999),
            btype="low",
        )
        h_ref = freqz(b_ref, a_ref, worN=omega)[1]
        ref_gain = np.abs(h_ref) ** 2

        ref_poly = int(opts["reference_savgol_polyorder"])
        ref_window = effective_window(
            _window_samples_from_ms(float(opts["reference_savgol_ms"]), fs=fs, minimum=5),
            ref_poly,
        )
        ref_coeff = savgol_coeffs(ref_window, ref_poly, use="conv")
        ref_gain *= _fir_gain_at_frequencies(ref_coeff, f_eval, fs)
        residual_gain = np.abs(1.0 - ref_gain)
    else:
        # Rolling median is nonlinear, so only the known linear stages can be
        # compensated when legacy behavior is explicitly requested.
        residual_gain = np.ones_like(f_eval, dtype=float)

    low = float(opts["bandpass_low_hz"]) / (0.5 * fs)
    high = float(opts["bandpass_high_hz"]) / (0.5 * fs)
    b_bp, a_bp = butter(
        int(opts["bandpass_order"]),
        [np.clip(low, 1e-6, 0.999998), np.clip(high, 2e-6, 0.999999)],
        btype="band",
    )
    h_bp = freqz(b_bp, a_bp, worN=omega)[1]
    bandpass_gain = np.abs(h_bp) ** 2

    post_poly = int(opts["post_bandpass_savgol_polyorder"])
    post_window = effective_window(
        _window_samples_from_ms(float(opts["post_bandpass_savgol_ms"]), fs=fs, minimum=5),
        post_poly,
    )
    post_coeff = savgol_coeffs(post_window, post_poly, use="conv")
    post_gain = _fir_gain_at_frequencies(post_coeff, f_eval, fs)

    gain = residual_gain * bandpass_gain * post_gain
    if input_hop_s is not None and np.isfinite(float(input_hop_s)) and float(input_hop_s) > 0:
        gain = gain * np.array([_linear_interpolation_gain(float(v), float(input_hop_s), float(fs))
                                for v in np.atleast_1d(f_eval)]).reshape(np.shape(gain))
    floor = max(1e-6, float(opts.get("dynamic_extent_gain_floor", 0.15)))
    return np.clip(gain, floor, np.inf)


def _cycle_period_samples(rate_raw: np.ndarray, valid: np.ndarray, fs: float, opts) -> int:
    """Samples in one vibrato period, from the median instantaneous rate of
    the central half of the excerpt (the edges carry analytic-signal
    transients)."""
    r = np.asarray(rate_raw, dtype=float)
    n = r.size
    core = r[n // 4: n - n // 4]
    core_valid = np.asarray(valid, dtype=bool)[n // 4: n - n // 4]
    low = float(opts["bandpass_low_hz"])
    high = float(opts["bandpass_high_hz"])
    core = core[core_valid & np.isfinite(core) & (core >= low) & (core <= high)]
    if core.size < 3:
        return 0
    rate = float(np.median(core))
    return int(round(fs / rate)) if rate > 0 else 0


def _nan_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that ignores NaN samples; the window shrinks
    symmetrically at the edges."""
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    filled = np.where(finite, x, 0.0)
    c = np.concatenate([[0.0], np.cumsum(filled)])
    k = np.concatenate([[0], np.cumsum(finite.astype(int))])
    n = x.size
    half_lo = window // 2
    half_hi = window - half_lo
    idx = np.arange(n)
    half = np.minimum(np.minimum(idx, n - 1 - idx), half_lo)
    lo = idx - half
    hi = np.minimum(n, idx + np.where(half < half_lo, half + 1, half_hi))
    if window % 2 == 1:
        hi = idx + half + 1
    total = c[hi] - c[lo]
    count = k[hi] - k[lo]
    out = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    out[~finite] = np.nan
    return out


# -----------------------------------------------------------------------------
# Core dynamics extraction
# -----------------------------------------------------------------------------


def _extract_vibrato_dynamics_legacy(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    audio_signal: Optional[np.ndarray] = None,
    sr: Optional[float] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> Dict[str, np.ndarray | float | str | bool]:
    """
    VibratoScope 2.1.x signal chain, kept unchanged so that results obtained
    with dynamics_2_2_corrections=False (the 2.0.3 compatibility set used
    for the published Core FM index) stay reproducible.
    """
    opts = dict(VIBRATO_DYNAMICS_DEFAULTS)
    if options:
        opts.update(options)

    fs = float(opts["resample_fs"])

    # 1) Estimate the slow intended-pitch line.
    t_uniform, f0_uniform, ref_hz = estimate_reference_pitch_line(
        times=times,
        pitch_hz=pitch_hz,
        fs=fs,
        reference_window_s=float(opts["reference_window_s"]),
        reference_method=str(opts.get("reference_method", "lowpass")),
        reference_lowpass_cutoff_hz=float(opts.get("reference_lowpass_cutoff_hz", 0.0)),
        reference_lowpass_order=int(opts.get("reference_lowpass_order", 4)),
        reference_savgol_ms=float(opts["reference_savgol_ms"]),
        reference_savgol_polyorder=int(opts["reference_savgol_polyorder"]),
        resample_method=str(opts["resample_method"]),
    )

    # 2) Remove slow drift by expressing pitch relative to the reference line.
    residual_cents = hz_to_cents_relative_to_reference(f0_uniform, ref_hz)

    # 3) Isolate the vibrato band.
    vibrato_component = _butter_filter(
        residual_cents,
        fs=fs,
        cutoff=(float(opts["bandpass_low_hz"]), float(opts["bandpass_high_hz"])),
        kind="band",
        order=int(opts["bandpass_order"]),
        preserve_nans=True,
    )

    post_bp_window = _window_samples_from_ms(float(opts["post_bandpass_savgol_ms"]), fs=fs, minimum=5)
    vibrato_component = _safe_savgol(
        vibrato_component,
        window_length=post_bp_window,
        polyorder=int(opts["post_bandpass_savgol_polyorder"]),
    )

    # 4) Analytic signal gives a continuous amplitude envelope and instantaneous phase.
    #    This avoids relying only on discrete peaks / troughs for the main dynamic model.
    valid = np.isfinite(vibrato_component)
    vib_fill = _nan_interp_1d(vibrato_component)
    analytic = hilbert(vib_fill)

    extent_raw = np.abs(analytic)
    phase_wrapped = np.angle(analytic)
    phase_raw = np.unwrap(phase_wrapped)
    rate_raw = np.gradient(phase_raw) * fs / (2.0 * np.pi)

    # Keep phase tracks available for later phase-sensitive regularity metrics.
    vibrato_phase_rad = phase_raw.copy()
    vibrato_phase_wrapped_rad = phase_wrapped.copy()
    instantaneous_rate_raw = rate_raw.copy()

    vibrato_phase_rad[~valid] = np.nan
    vibrato_phase_wrapped_rad[~valid] = np.nan
    instantaneous_rate_raw[~valid] = np.nan

    # 5) Smooth the dynamic rate and compensate the known filter response
    # before smoothing the extent envelope.
    extent_window = _window_samples_from_ms(float(opts["extent_savgol_ms"]), fs=fs, minimum=5)
    rate_window = _window_samples_from_ms(float(opts["rate_savgol_ms"]), fs=fs, minimum=5)
    dynamic_rate = _safe_savgol(rate_raw, rate_window, int(opts["rate_savgol_polyorder"]))

    if bool(opts.get("correct_dynamic_extent_filter_gain", True)):
        extent_gain = _dynamic_extent_preprocessing_gain(
            dynamic_rate, fs, opts, n_samples=len(vib_fill)
        )
        extent_for_smoothing = extent_raw / extent_gain
    else:
        extent_for_smoothing = extent_raw
    dynamic_extent = _safe_savgol(
        extent_for_smoothing, extent_window, int(opts["extent_savgol_polyorder"])
    )

    # Core FM verification (2026-12): optional period-synchronous tracks.
    # dynamic_rate and dynamic_extent become centred one-period moving
    # averages of the raw analytic rate and gain-corrected envelope (edge
    # padded).  The Savitzky-Golay rate is kept for phase-slip continuity.
    savgol_rate_for_slips = None
    if bool(opts.get("period_synchronous_tracks", False)):
        savgol_rate_for_slips = dynamic_rate.copy()
        finite_rate = rate_raw[valid & np.isfinite(rate_raw)]
        finite_rate = finite_rate[finite_rate > 0]
        n_period = 0
        if finite_rate.size >= 5:
            median_rate = float(np.median(finite_rate))
            if np.isfinite(median_rate) and median_rate > 0:
                n_period = max(3, int(round(fs / median_rate)))
        if n_period >= 3:
            def _period_mean(x):
                x = _nan_interp_1d(np.asarray(x, dtype=float))
                half = n_period // 2
                xp = np.pad(x, (half, n_period - 1 - half), mode="edge")
                return np.convolve(xp, np.ones(n_period) / n_period, mode="valid")[: len(x)]
            dynamic_rate = _period_mean(rate_raw)
            dynamic_extent = _period_mean(extent_for_smoothing)

    # 2.1.0: cycle-synchronous smoothing.  For a non-sinusoidal (periodic but
    # asymmetric) vibrato waveform, the analytic-signal envelope and
    # instantaneous frequency oscillate at the vibrato rate itself; the
    # Savitzky-Golay passband retains part of that ripple, which was
    # reported as rate/extent instability.  A centred moving average of one
    # vibrato period removes ripple at the vibrato rate and its harmonics
    # while leaving the mean rate and extent unchanged.
    if bool(opts.get("cycle_synchronous_smoothing", True)) and not bool(opts.get("period_synchronous_tracks", False)):
        period_samples = _cycle_period_samples(rate_raw, valid, fs, opts)
        if period_samples >= 3:
            dynamic_rate = _nan_moving_average(dynamic_rate, period_samples)
            dynamic_extent = _nan_moving_average(dynamic_extent, period_samples)

    # RFC is defined here as the instantaneous rate of frequency change of the
    # de-drifted vibrato component, expressed in cents/s.
    rfc_raw = np.gradient(vib_fill, 1.0 / fs)
    if bool(opts.get("rfc_within_cycle", True)):
        # 2.1.0: RFC is an intra-cycle quantity.  The former smoothing with
        # the rate window (161 ms, about one vibrato period) attenuated it by
        # about 20% at 5.5 Hz.  The vibrato component is already smoothed by
        # the band-pass and post-band-pass filters, so only their known gain
        # at the local vibrato rate is compensated here.
        if bool(opts.get("correct_dynamic_extent_filter_gain", True)):
            dynamic_rfc = rfc_raw / extent_gain
        else:
            dynamic_rfc = rfc_raw.copy()
    else:
        dynamic_rfc = _safe_savgol(rfc_raw, rate_window, int(opts["rate_savgol_polyorder"]))
    dynamic_abs_rfc = np.abs(dynamic_rfc)

    dynamic_extent[~valid] = np.nan
    dynamic_rate[~valid] = np.nan
    dynamic_rfc[~valid] = np.nan
    dynamic_abs_rfc[~valid] = np.nan

    # Keep rate inside a plausible range, but do not hard-drop immediately.
    low = float(opts["bandpass_low_hz"])
    high = float(opts["bandpass_high_hz"])
    dynamic_rate[(dynamic_rate < low * 0.5) | (dynamic_rate > high * 1.5)] = np.nan
    dynamic_rfc[~np.isfinite(dynamic_rate)] = np.nan
    dynamic_abs_rfc[~np.isfinite(dynamic_rate)] = np.nan
    if savgol_rate_for_slips is not None:
        savgol_rate_for_slips[~valid] = np.nan
        savgol_rate_for_slips[(savgol_rate_for_slips < low * 0.5) | (savgol_rate_for_slips > high * 1.5)] = np.nan

    # 6) Modulation energy is based on a normalized dynamic extent envelope.
    modulation_energy = _normalize_01(dynamic_extent)

    # 7) Optional observed RMS-envelope FM/AM coupling track.
    # This uses the RMS amplitude envelope of the audio. It is not a
    # source-filter decomposition and should not be interpreted as proof
    # of active amplitude vibrato.
    amplitude_rms_db = None
    amplitude_component_db = None
    coupling_r = np.nan
    coupling_lag_s = np.nan
    coupling_label = "not_available"

    if bool(opts.get("compute_amplitude_coupling", True)) and audio_signal is not None and sr is not None:
        amplitude_rms_db = compute_amplitude_envelope_db(
            audio_signal=audio_signal,
            sr=float(sr),
            target_times=t_uniform,
            window_ms=float(opts["rms_window_ms"]),
            floor_db=float(opts["rms_floor_db"]),
        )

        # Remove slow loudness drift and isolate modulation in the same band.
        amp_ref = _rolling_nanmedian(amplitude_rms_db, _window_samples_from_s(float(opts["reference_window_s"]), fs=fs, minimum=5))
        amp_resid = amplitude_rms_db - amp_ref
        amplitude_component_db = _butter_filter(
            amp_resid,
            fs=fs,
            cutoff=(float(opts["bandpass_low_hz"]), float(opts["bandpass_high_hz"])),
            kind="band",
            order=int(opts["bandpass_order"]),
            preserve_nans=True,
        )
        amplitude_component_db = _safe_savgol(amplitude_component_db, post_bp_window, int(opts["post_bandpass_savgol_polyorder"]))

        coupling_r = _pearsonr_safe(vibrato_component, amplitude_component_db)

        # Lag of the AM component after the FM component (2.1.0 convention:
        # positive = AM follows FM; searched within half a vibrato period on
        # time-aligned series; see am_lag_after_fm_s).
        from vibrato_source_filter_amfm import am_lag_after_fm_s
        coupling_lag_s = am_lag_after_fm_s(vibrato_component, amplitude_component_db, fs, max_lag_s=0.25)

        if np.isfinite(coupling_r):
            coupling_label = _label_fmam_correlation(coupling_r)

    return {
        "times_uniform": t_uniform,
        "pitch_uniform_hz": f0_uniform,
        "reference_pitch_hz": ref_hz,
        "residual_cents": residual_cents,
        "vibrato_component_cents": vibrato_component,
        "dynamic_extent_cents": dynamic_extent,
        "dynamic_rate_hz": dynamic_rate,
        "savgol_rate_for_slips_hz": savgol_rate_for_slips,
        "dynamic_rfc_cents_per_s": dynamic_rfc,
        "dynamic_abs_rfc_cents_per_s": dynamic_abs_rfc,
        "modulation_energy": modulation_energy,
        "vibrato_phase_rad": vibrato_phase_rad,
        "vibrato_phase_wrapped_rad": vibrato_phase_wrapped_rad,
        "instantaneous_rate_raw_hz": instantaneous_rate_raw,
        "amplitude_rms_db": amplitude_rms_db,
        "amplitude_component_db": amplitude_component_db,
        "amplitude_coupling_r": coupling_r,
        "amplitude_coupling_lag_s": coupling_lag_s,
        "amplitude_coupling_label": coupling_label,
    }


# -----------------------------------------------------------------------------
# VibratoScope 2.2.0: corrected signal chain
# -----------------------------------------------------------------------------


def _burg_ar_coefficients(x: np.ndarray, order: int) -> np.ndarray:
    """Burg autoregressive coefficients a[0..p] (a[0] = 1) of a zero-mean series.

    The Burg recursion always gives a stable model, so the continuation it
    predicts cannot grow without bound.
    """
    x = np.asarray(x, dtype=float)
    f = x[1:].copy()
    b = x[:-1].copy()
    a = np.array([1.0])
    for _ in range(int(order)):
        if f.size < 2:
            break
        den = float(np.dot(f, f) + np.dot(b, b))
        if den <= 1e-300:
            break
        k = -2.0 * float(np.dot(f, b)) / den
        a = np.concatenate([a, [0.0]]) + k * np.concatenate([[0.0], a[::-1]])
        f, b = (f + k * b)[1:], (b + k * f)[:-1]
    return a


def _ar_continuation(x: np.ndarray, n_pad: int, order: int, fit_samples: int, fs: float) -> Optional[np.ndarray]:
    """Continue ``x`` forward by ``n_pad`` samples with linear prediction.

    A straight line (fitted only when at least 0.75 s is available, otherwise
    the mean) carries the slow pitch trend; a Burg AR model of the remainder
    carries the vibrato.  Returns None when the series is too short.
    """
    seg = np.asarray(x[-int(fit_samples):], dtype=float)
    m = seg.size
    order = int(min(int(order), m // 3))
    if m < 8 or order < 2:
        return None
    idx = np.arange(m, dtype=float)
    if m >= int(round(0.75 * fs)):
        slope, intercept = np.polyfit(idx, seg, 1)
    else:
        slope, intercept = 0.0, float(np.mean(seg))
    resid = seg - (slope * idx + intercept)
    a = _burg_ar_coefficients(resid, order)
    p = a.size - 1
    if p < 1:
        return None
    hist = np.concatenate([resid, np.zeros(n_pad)])
    coeff = a[1:][::-1]
    for i in range(n_pad):
        hist[m + i] = -float(np.dot(coeff, hist[m + i - p:m + i]))
    out = hist[m:] + slope * (m + np.arange(n_pad)) + intercept
    spread = float(np.max(seg) - np.min(seg))
    if not np.all(np.isfinite(out)) or np.max(np.abs(out - np.mean(seg))) > 5.0 * spread + 1e-9:
        return None
    return out


def _extend_for_filtering(x: np.ndarray, n_pad: int, order: int, fs: float) -> Tuple[np.ndarray, int, int]:
    """Extend a gap-free series at both ends before filtering.

    VibratoScope 2.2.0.  The zero-phase filters and the FFT-based Hilbert
    transform need data beyond the excerpt; the transform treats the series
    as periodic, so without an extension the vibrato of one end of the ROI
    leaks into the other end.  The series is continued by linear prediction
    (Burg AR), which continues a vibrato as a vibrato and a straight tone as
    a straight tone.  A mirror (even) reflection is used when the series is
    too short for a prediction model.

    Returns (extended series, samples added on the left, samples added on the right).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    n_pad = int(max(0, n_pad))
    if n_pad == 0 or n < 3:
        return x.copy(), 0, 0
    fit = int(round(1.5 * fs))
    right = _ar_continuation(x, n_pad, order, fit, fs)
    left = _ar_continuation(x[::-1], n_pad, order, fit, fs)
    if right is None or left is None:
        p = min(n_pad, n - 1)
        return np.concatenate([x[p:0:-1], x, x[-2:-p - 2:-1]]), p, p
    return np.concatenate([left[::-1], x, right]), n_pad, n_pad


def _reference_log2_line(log2_f0: np.ndarray, fs: float, opts: Dict[str, float | str | bool]) -> np.ndarray:
    """Slow reference line of a log2-F0 series (same filters as
    estimate_reference_pitch_line)."""
    reference_method = str(opts.get("reference_method", "lowpass")).strip().lower()
    if reference_method == "rolling_median":
        med_window = _window_samples_from_s(float(opts["reference_window_s"]), fs=fs, force_odd=True, minimum=5)
        log2_ref = _rolling_nanmedian(log2_f0, med_window)
    else:
        cutoff = float(opts.get("reference_lowpass_cutoff_hz", 0.0))
        if not np.isfinite(cutoff) or cutoff <= 0:
            cutoff = min(1.5, max(0.25, 0.5 / max(float(opts["reference_window_s"]), 1e-6)))
        log2_ref = _butter_filter(
            log2_f0, fs=fs, cutoff=float(cutoff), kind="low",
            order=int(opts.get("reference_lowpass_order", 4)), preserve_nans=True,
        )
    sg_window = _window_samples_from_ms(float(opts["reference_savgol_ms"]), fs=fs, force_odd=True, minimum=5)
    return _safe_savgol(log2_ref, window_length=sg_window, polyorder=int(opts["reference_savgol_polyorder"]))


def _linear_interpolation_gain(frequency_hz: float, hop_s: float, fs: float) -> float:
    """Amplitude gain of a sinusoid sampled every ``hop_s`` and linearly
    interpolated onto a grid of rate ``fs`` (grid aligned with the first frame).

    Linear interpolation multiplies the spectrum by sinc^2(f * hop); the
    spectral images at multiples of 1 / hop that are also multiples of ``fs``
    fold back onto the modulation frequency.  The gain is 1 when the frames
    already lie on the grid.
    """
    if not (np.isfinite(frequency_hz) and np.isfinite(hop_s) and hop_s > 0 and fs > 0):
        return 1.0
    m = np.arange(-200, 201, dtype=float)
    ratio = m / (hop_s * fs)
    folds = np.abs(ratio - np.round(ratio)) < 1e-6
    gain = float(np.sum(np.sinc(frequency_hz * hop_s + m[folds]) ** 2))
    return float(np.clip(gain, 0.05, 1.0))


def _odd_window(n: int) -> int:
    n = int(n)
    return n + 1 if n % 2 == 0 else n


def _core_rate_from_raw(rate_raw: np.ndarray, envelope_raw: np.ndarray, low: float, high: float,
                        fs: float = 100.0) -> float:
    """Core vibrato rate of the excerpt.

    For a non-sinusoidal vibrato the instantaneous rate and the envelope
    both oscillate within every cycle, and the rate is high exactly where
    the envelope is high, so a median of the instantaneous rate over the
    "strong" samples is biased (6.2 Hz for a 5.5 Hz vibrato with a 40 %
    second harmonic).  The estimate is therefore made on quantities
    averaged over whole cycles:
    1. the strong part of the excerpt is where the envelope, averaged over
       0.36 s, is at least half of its 90th percentile;
    2. a first rate is the mean phase advance per second there (the mean of
       the instantaneous rate), which does not depend on the waveform;
    3. the core rate is the median, over the strong part, of the
       instantaneous rate averaged over one period of that first rate.
    """
    r = np.asarray(rate_raw, dtype=float)
    e = np.asarray(envelope_raw, dtype=float)
    finite = np.isfinite(r) & np.isfinite(e)
    if np.sum(finite) < 5:
        return np.nan
    e_smooth = _nan_moving_average(e, _odd_window(max(3, int(round(0.36 * fs)))))
    ok = finite & np.isfinite(e_smooth)
    if np.sum(ok) < 5:
        return np.nan
    strong = ok & (e_smooth >= 0.5 * float(np.percentile(e_smooth[ok], 90.0)))
    if np.sum(strong) < 5:
        strong = ok
    first = float(np.mean(np.clip(r[strong], 0.0, 2.0 * high)))
    if not (np.isfinite(first) and low <= first <= high):
        return np.nan
    r_cycle = _nan_moving_average(r, _odd_window(max(3, int(round(fs / first)))))
    sel = strong & np.isfinite(r_cycle) & (r_cycle >= low) & (r_cycle <= high)
    if np.sum(sel) < 5:
        return first
    return float(np.median(r_cycle[sel]))


def _extract_core_tracks_2_2(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    opts: Dict[str, float | str | bool],
) -> Dict[str, np.ndarray | float | int | bool]:
    """VibratoScope 2.2.0 signal chain.

    Differences from 2.1.x:
    - gaps between pitch frames longer than max(max_bridged_gap_s, 2.5
      frame hops) stay NaN and every voiced segment is analysed on its own
      (shorter tracker dropouts are interpolated);
    - every segment is extended by linear prediction before filtering and
      before the Hilbert transform, then cropped;
    - the known filter gain is compensated at one rate, the core vibrato
      rate of the excerpt, and includes the frame-hop interpolation gain;
    - the dynamic tracks are NaN within edge_trim_cycles of every segment
      end, and the rate is NaN where the half-extent is below the presence
      threshold (no vibrato, so no rate).
    """
    fs = float(opts["resample_fs"])
    low = float(opts["bandpass_low_hz"])
    high = float(opts["bandpass_high_hz"])
    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)
    n_in = min(times.size, pitch_hz.size)
    times, pitch_hz = times[:n_in], pitch_hz[:n_in]
    voiced = np.isfinite(times) & np.isfinite(pitch_hz) & (pitch_hz > 0)

    t_sorted = np.sort(times[voiced])
    steps = np.diff(t_sorted)
    steps = steps[steps > 0]
    input_hop_s = float(np.median(steps)) if steps.size else np.nan

    t_uniform, f0_uniform = _resample_to_uniform_time(
        times[voiced], pitch_hz[voiced], new_sr=fs,
        method=str(opts["resample_method"]),
        max_gap_s=float(opts.get("max_bridged_gap_s", 0.08)),
    )
    if t_uniform is None or f0_uniform is None:
        raise ValueError("Could not build a uniform pitch contour for dynamics analysis.")
    f0_uniform = _as_float_array(f0_uniform)
    valid0 = np.isfinite(f0_uniform) & (f0_uniform > 0)
    if np.sum(valid0) < 3:
        raise ValueError("Too few valid pitch values are available for dynamics analysis.")

    n = f0_uniform.size
    nan = lambda: np.full(n, np.nan, dtype=float)
    ref_hz, residual, component = nan(), nan(), nan()
    phase, phase_wrapped, rate_raw, envelope_raw = nan(), nan(), nan(), nan()
    dynamic_rate, dynamic_extent, dynamic_rfc = nan(), nan(), nan()
    savgol_rate = nan()

    post_bp_window = _window_samples_from_ms(float(opts["post_bandpass_savgol_ms"]), fs=fs, minimum=5)
    post_poly = int(opts["post_bandpass_savgol_polyorder"])
    extent_window = _window_samples_from_ms(float(opts["extent_savgol_ms"]), fs=fs, minimum=5)
    rate_window = _window_samples_from_ms(float(opts["rate_savgol_ms"]), fs=fs, minimum=5)
    min_segment = max(8, int(round(float(opts.get("min_segment_s", 0.35)) * fs)))
    n_pad = int(round(float(opts.get("edge_extension_s", 1.0)) * fs))
    ar_order = int(opts.get("edge_extension_ar_order", 24))

    # Pass 1: per voiced segment, extended contour -> component -> analytic signal.
    segments = []
    for s, e in _contiguous_true_runs(valid0):
        if (e - s + 1) < min_segment:
            continue
        log2_ext, pad_l, pad_r = _extend_for_filtering(np.log2(f0_uniform[s:e + 1]), n_pad, ar_order, fs)
        log2_ref = _reference_log2_line(log2_ext, fs, opts)
        resid_ext = 1200.0 * (log2_ext - log2_ref)
        comp_ext = _butter_filter(resid_ext, fs=fs, cutoff=(low, high), kind="band",
                                  order=int(opts["bandpass_order"]), preserve_nans=True)
        comp_ext = _safe_savgol(comp_ext, window_length=post_bp_window, polyorder=post_poly)
        analytic = hilbert(comp_ext)
        env_ext = np.abs(analytic)
        wrapped_ext = np.angle(analytic)
        phase_ext = np.unwrap(wrapped_ext)
        rate_ext = np.gradient(phase_ext) * fs / (2.0 * np.pi)
        rfc_ext = np.gradient(comp_ext, 1.0 / fs)
        crop = slice(pad_l, pad_l + (e - s + 1))
        ref_hz[s:e + 1] = 2.0 ** log2_ref[crop]
        residual[s:e + 1] = resid_ext[crop]
        component[s:e + 1] = comp_ext[crop]
        phase[s:e + 1] = phase_ext[crop]
        phase_wrapped[s:e + 1] = wrapped_ext[crop]
        rate_raw[s:e + 1] = rate_ext[crop]
        envelope_raw[s:e + 1] = env_ext[crop]
        segments.append((s, e, crop, env_ext, rate_ext, rfc_ext, comp_ext.size))

    # One rate for the whole excerpt: gain compensation and period smoothing.
    core_rate = _core_rate_from_raw(rate_raw, envelope_raw, low, high, fs)
    period_samples = int(round(fs / core_rate)) if np.isfinite(core_rate) and core_rate > 0 else 0

    extent_gain = 1.0
    rfc_gain = 1.0
    if bool(opts.get("correct_dynamic_extent_filter_gain", True)) and np.isfinite(core_rate):
        hop_for_gain = None
        if bool(opts.get("compensate_input_hop", True)) and str(opts["resample_method"]).strip().lower() == "linear":
            hop_for_gain = input_hop_s
        n_min = min([seg[6] for seg in segments]) if segments else None
        extent_gain = float(_dynamic_extent_preprocessing_gain(
            np.array([core_rate]), fs, opts, n_samples=n_min, input_hop_s=hop_for_gain)[0])
        # np.gradient is a central difference: gain sin(w) / w at w = 2 pi f / fs.
        rfc_gain = extent_gain * float(np.sinc(2.0 * core_rate / fs))

    # Pass 2: smoothing on the extended series, then crop.
    period_sync = bool(opts.get("period_synchronous_tracks", False))
    cycle_sync = bool(opts.get("cycle_synchronous_smoothing", True))
    window = _odd_window(period_samples) if period_samples >= 3 else 0
    for s, e, crop, env_ext, rate_ext, rfc_ext, _ in segments:
        sg_rate = _safe_savgol(rate_ext, rate_window, int(opts["rate_savgol_polyorder"]))
        if period_sync and window:
            rate_s = _nan_moving_average(rate_ext, window)
            extent_s = _nan_moving_average(env_ext / extent_gain, window)
        else:
            rate_s = sg_rate
            extent_s = _safe_savgol(env_ext / extent_gain, extent_window, int(opts["extent_savgol_polyorder"]))
            if cycle_sync and window:
                rate_s = _nan_moving_average(rate_s, window)
                extent_s = _nan_moving_average(extent_s, window)
        if bool(opts.get("rfc_within_cycle", True)):
            rfc_s = rfc_ext / rfc_gain
        else:
            rfc_s = _safe_savgol(rfc_ext, rate_window, int(opts["rate_savgol_polyorder"]))
        dynamic_rate[s:e + 1] = rate_s[crop]
        dynamic_extent[s:e + 1] = extent_s[crop]
        dynamic_rfc[s:e + 1] = rfc_s[crop]
        savgol_rate[s:e + 1] = sg_rate[crop]

    # Edge trimming: even with the extension, the first and last fraction of
    # a cycle of each segment rests partly on predicted data.
    reference_period = period_samples if period_samples >= 3 else int(round(fs / 5.5))
    trim = int(round(float(opts.get("edge_trim_cycles", 0.5)) * reference_period))
    if trim > 0:
        for s, e, *_ in segments:
            k = min(trim, (e - s + 1) // 2)
            for track in (dynamic_rate, dynamic_extent, dynamic_rfc, savgol_rate):
                track[s:s + k] = np.nan
                track[e - k + 1:e + 1] = np.nan
    dynamic_extent = np.maximum(dynamic_extent, 0.0)

    dynamic_rate[(dynamic_rate < low * 0.5) | (dynamic_rate > high * 1.5)] = np.nan
    savgol_rate[(savgol_rate < low * 0.5) | (savgol_rate > high * 1.5)] = np.nan

    # Core half-extent and presence threshold.  Below the absolute floor the
    # excerpt has no vibrato; below the presence threshold a sample has none.
    modulation_energy = _normalize_01(dynamic_extent)
    strong = np.isfinite(dynamic_extent) & np.isfinite(modulation_energy) & (modulation_energy >= 0.35)
    core_extent = float(np.median(dynamic_extent[strong])) if np.sum(strong) >= 5 else np.nan
    floor = float(opts.get("min_vibrato_half_extent_cents", 10.0))
    vibrato_detected = bool(np.isfinite(core_extent) and core_extent >= floor and np.isfinite(core_rate))
    presence_threshold = float(opts["emergence_ratio"]) * core_extent if vibrato_detected else np.nan

    if vibrato_detected:
        absent = np.isfinite(dynamic_extent) & (dynamic_extent < presence_threshold)
        dynamic_rate[absent] = np.nan
        savgol_rate[absent] = np.nan
    else:
        dynamic_rate[:] = np.nan
        savgol_rate[:] = np.nan
    dynamic_rfc[~np.isfinite(dynamic_extent)] = np.nan
    dynamic_abs_rfc = np.abs(dynamic_rfc)

    return {
        "fs": fs,
        "times_uniform": t_uniform,
        "pitch_uniform_hz": f0_uniform,
        "reference_pitch_hz": ref_hz,
        "residual_cents": residual,
        "vibrato_component_cents": component,
        "dynamic_extent_cents": dynamic_extent,
        "dynamic_rate_hz": dynamic_rate,
        "savgol_rate_for_slips_hz": savgol_rate if period_sync else None,
        "dynamic_rfc_cents_per_s": dynamic_rfc,
        "dynamic_abs_rfc_cents_per_s": dynamic_abs_rfc,
        "modulation_energy": modulation_energy,
        "vibrato_phase_rad": phase,
        "vibrato_phase_wrapped_rad": phase_wrapped,
        "instantaneous_rate_raw_hz": rate_raw,
        "post_bp_window": post_bp_window,
        "core_rate_hz": core_rate,
        "core_extent_cents": core_extent,
        "presence_threshold_cents": presence_threshold,
        "vibrato_detected": vibrato_detected,
        "period_samples": period_samples,
        "edge_trim_samples": trim,
        "input_hop_s": input_hop_s,
        "extent_gain": extent_gain,
    }


def _vibrato_present_mask(tracks: Dict[str, np.ndarray | float | int | bool]) -> np.ndarray:
    """Samples whose half-extent is at or above the presence threshold
    (all False when the excerpt has no vibrato)."""
    extent = _as_float_array(tracks["dynamic_extent_cents"])
    threshold = float(tracks.get("presence_threshold_cents", np.nan))
    if not bool(tracks.get("vibrato_detected", False)) or not np.isfinite(threshold):
        return np.zeros(extent.size, dtype=bool)
    return np.isfinite(extent) & (extent >= threshold)


def _amplitude_component_2_2(
    amplitude_rms_db: np.ndarray,
    vibrato_component: np.ndarray,
    trim: int,
    fs: float,
    opts: Dict[str, float | str | bool],
    post_bp_window: int,
) -> np.ndarray:
    """Vibrato-band component of the RMS level (dB), one voiced segment at a time.

    For every segment of the vibrato component the level series, without
    the ``trim`` samples at each end, is extended by linear prediction,
    de-trended with the slow reference filter, band-passed and smoothed
    exactly like the pitch, then cropped.  NaN elsewhere.
    """
    level = _as_float_array(amplitude_rms_db)
    comp = _as_float_array(vibrato_component)
    n = min(level.size, comp.size)
    out = np.full(level.size, np.nan, dtype=float)
    n_pad = int(round(float(opts.get("edge_extension_s", 1.0)) * fs))
    order = int(opts.get("edge_extension_ar_order", 24))
    for s, e in _contiguous_true_runs(np.isfinite(comp[:n])):
        s2, e2 = s + int(trim), e - int(trim)
        if (e2 - s2 + 1) < 8:
            continue
        seg = level[s2:e2 + 1]
        if np.sum(np.isfinite(seg)) < 8:
            continue
        seg = _nan_interp_1d(seg)
        ext, pad_l, _ = _extend_for_filtering(seg, n_pad, order, fs)
        resid = ext - _reference_log2_line(ext, fs, opts)
        band = _butter_filter(
            resid, fs=fs,
            cutoff=(float(opts["bandpass_low_hz"]), float(opts["bandpass_high_hz"])),
            kind="band", order=int(opts["bandpass_order"]), preserve_nans=True,
        )
        band = _safe_savgol(band, post_bp_window, int(opts["post_bandpass_savgol_polyorder"]))
        out[s2:e2 + 1] = band[pad_l:pad_l + seg.size]
    return out


def _amfm_phase_metrics_2_2(
    fm_phase_rad: Optional[np.ndarray],
    am_component: Optional[np.ndarray],
    usable: np.ndarray,
    n_pad: int,
    order: int,
    fs: float,
) -> Dict[str, float | str]:
    """AM/FM phase lag and phase-locking value (2.2.0).

    The FM phase is the analytic phase already computed on the extended
    vibrato component.  The AM phase is computed per segment on the AM
    component extended by linear prediction, so the circular Hilbert
    transform does not distort the ends.  Lag = angle of the mean of
    exp(i (phase_FM - phase_AM)) over the usable samples (positive: AM
    after FM); PLV = modulus of that mean.
    """
    not_available = {
        "amfm_phase_lag_rad": np.nan,
        "amfm_phase_lag_degrees": np.nan,
        "amfm_phase_locking_value": np.nan,
        "amfm_phase_stability_label": "not_available",
    }
    if fm_phase_rad is None or am_component is None:
        return not_available
    fm_phase = _as_float_array(fm_phase_rad)
    am = _as_float_array(am_component)
    n = min(fm_phase.size, am.size, len(usable))
    am_phase = np.full(n, np.nan, dtype=float)
    for s, e in _contiguous_true_runs(np.isfinite(am[:n])):
        if (e - s + 1) < 8:
            continue
        ext, pad_l, _ = _extend_for_filtering(am[s:e + 1], n_pad, order, fs)
        am_phase[s:e + 1] = np.angle(hilbert(ext))[pad_l:pad_l + (e - s + 1)]
    valid = np.asarray(usable[:n], dtype=bool) & np.isfinite(fm_phase[:n]) & np.isfinite(am_phase)
    if np.sum(valid) < 10:
        return not_available
    mean_vector = np.mean(np.exp(1j * (fm_phase[:n][valid] - am_phase[valid])))
    lag_rad = float(np.angle(mean_vector))
    plv = float(np.abs(mean_vector))
    return {
        "amfm_phase_lag_rad": lag_rad,
        "amfm_phase_lag_degrees": float(np.degrees(lag_rad)),
        "amfm_phase_locking_value": plv,
        "amfm_phase_stability_label": _phase_label_from_plv(plv),
    }


def extract_vibrato_dynamics(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    audio_signal: Optional[np.ndarray] = None,
    sr: Optional[float] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> Dict[str, np.ndarray | float | str | bool]:
    """
    Extract continuous vibrato dynamics from a single pitch contour.

    Returns a dictionary of intermediate signals that are later interpreted by
    the higher-level analysis function.  With ``dynamics_2_2_corrections``
    (default) the 2.2.0 chain is used (see _extract_core_tracks_2_2); with
    False the 2.1.x chain is reproduced.

    Units: dynamic_extent_cents is a half-extent (zero-to-peak amplitude of
    the 2-15 Hz vibrato component) in cents; dynamic_rate_hz in Hz;
    dynamic_rfc_cents_per_s in cents/s; modulation_energy is the half-extent
    divided by its 75th percentile and clipped to 1 (an amplitude ratio).
    """
    opts = dict(VIBRATO_DYNAMICS_DEFAULTS)
    if options:
        opts.update(options)
    if not bool(opts.get("dynamics_2_2_corrections", True)):
        return _extract_vibrato_dynamics_legacy(times, pitch_hz, audio_signal=audio_signal, sr=sr, options=options)

    out = _extract_core_tracks_2_2(times, pitch_hz, opts)
    fs = float(out.pop("fs"))
    post_bp_window = int(out.pop("post_bp_window"))
    t_uniform = out["times_uniform"]
    vibrato_component = out["vibrato_component_cents"]

    # Optional observed RMS-envelope FM/AM coupling track.
    # 2.2.0: the AM component is treated like the FM tracks.  The RMS level
    # at the very ends of a segment (truncated RMS window, fade of the
    # recording) is left out before filtering, the series is extended by
    # linear prediction before the zero-phase filters, the slow level is
    # removed with the same linear low-pass reference as the pitch (2.1.x:
    # rolling median, unpadded filters; the edge transients reached 5 SD and
    # entered r, lag and PLV), and the statistics use only the samples
    # where vibrato is present.
    amplitude_rms_db = None
    amplitude_component_db = None
    coupling_r = np.nan
    coupling_lag_s = np.nan
    coupling_label = "not_available"

    if bool(opts.get("compute_amplitude_coupling", True)) and audio_signal is not None and sr is not None:
        amplitude_rms_db = compute_amplitude_envelope_db(
            audio_signal=audio_signal,
            sr=float(sr),
            target_times=t_uniform,
            window_ms=float(opts["rms_window_ms"]),
            floor_db=float(opts["rms_floor_db"]),
        )
        amplitude_component_db = _amplitude_component_2_2(
            amplitude_rms_db, vibrato_component, int(out["edge_trim_samples"]), fs, opts, post_bp_window)

        present = _vibrato_present_mask(out)
        usable = present & np.isfinite(vibrato_component) & np.isfinite(amplitude_component_db)
        if np.sum(usable) >= 10:
            fm_used = np.where(usable, vibrato_component, np.nan)
            am_used = np.where(usable, amplitude_component_db, np.nan)
            coupling_r = _pearsonr_safe(fm_used, am_used)
            from vibrato_source_filter_amfm import am_lag_after_fm_s
            coupling_lag_s = am_lag_after_fm_s(fm_used, am_used, fs, max_lag_s=0.25)
            if np.isfinite(coupling_r):
                coupling_label = _label_fmam_correlation(coupling_r)

    out.update({
        "amplitude_rms_db": amplitude_rms_db,
        "amplitude_component_db": amplitude_component_db,
        "amplitude_coupling_r": coupling_r,
        "amplitude_coupling_lag_s": coupling_lag_s,
        "amplitude_coupling_label": coupling_label,
    })
    return out


# -----------------------------------------------------------------------------
# Higher-level interpretation logic
# -----------------------------------------------------------------------------


def _find_longest_run(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """Return the longest contiguous True run or None."""
    runs = _contiguous_true_runs(mask)
    if not runs:
        return None
    lengths = [e - s + 1 for s, e in runs]
    return runs[int(np.argmax(lengths))]


def _build_stable_mask(
    extent: np.ndarray,
    rate: np.ndarray,
    energy: np.ndarray,
    fs: float,
    stable_extent_tol_ratio: float,
    stable_rate_tol_ratio: float,
    min_stable_duration_s: float,
    merge_short_gaps_s: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Build a boolean mask identifying probable steady-state vibrato.

    Strategy
    --------
    1. Focus on the energetically stronger part of the vibrato envelope.
    2. Estimate core medians for extent and rate from that active zone.
    3. Mark samples as stable when extent and rate both remain near those medians.
    4. Merge very short internal gaps and remove very short unstable detections.
    """
    extent = _as_float_array(extent)
    rate = _as_float_array(rate)
    energy = _as_float_array(energy)

    active = np.isfinite(extent) & np.isfinite(rate) & np.isfinite(energy) & (energy >= 0.35)
    if np.sum(active) < 5:
        return np.zeros_like(extent, dtype=bool), {
            "core_extent": np.nan,
            "core_rate": np.nan,
            "extent_tol": np.nan,
            "rate_tol": np.nan,
        }

    core_extent = float(np.nanmedian(extent[active]))
    core_rate = float(np.nanmedian(rate[active]))

    extent_tol = max(3.0, core_extent * float(stable_extent_tol_ratio))
    rate_tol = max(0.20, core_rate * float(stable_rate_tol_ratio))

    stable = (
        np.isfinite(extent) &
        np.isfinite(rate) &
        np.isfinite(energy) &
        (energy >= 0.35) &
        (np.abs(extent - core_extent) <= extent_tol) &
        (np.abs(rate - core_rate) <= rate_tol)
    )

    stable = _merge_short_false_gaps(stable, max_gap_samples=int(round(float(merge_short_gaps_s) * fs)))
    stable = _remove_short_true_runs(stable, min_run_samples=max(1, int(round(float(min_stable_duration_s) * fs))))

    return stable, {
        "core_extent": core_extent,
        "core_rate": core_rate,
        "extent_tol": extent_tol,
        "rate_tol": rate_tol,
    }


def _compute_stability_score(extent: np.ndarray, rate: np.ndarray, stable_info: Dict[str, float]) -> np.ndarray:
    """
    Compute a continuous 0-1 stability score.

    A score of 1 means the local extent and rate are very close to the stable
    vibrato medians. A score near 0 means the vibrato is dynamically unstable,
    absent, or highly deviant from the steady region.
    """
    extent = _as_float_array(extent)
    rate = _as_float_array(rate)
    out = np.full_like(extent, np.nan, dtype=float)

    core_extent = float(stable_info.get("core_extent", np.nan))
    core_rate = float(stable_info.get("core_rate", np.nan))
    extent_tol = float(stable_info.get("extent_tol", np.nan))
    rate_tol = float(stable_info.get("rate_tol", np.nan))

    if not (np.isfinite(core_extent) and np.isfinite(core_rate) and np.isfinite(extent_tol) and np.isfinite(rate_tol)):
        return out

    valid = np.isfinite(extent) & np.isfinite(rate)
    if not np.any(valid):
        return out

    extent_dev = np.abs(extent[valid] - core_extent) / max(extent_tol, 1e-6)
    rate_dev = np.abs(rate[valid] - core_rate) / max(rate_tol, 1e-6)
    combined = 0.5 * extent_dev + 0.5 * rate_dev
    out[valid] = np.clip(1.0 - combined, 0.0, 1.0)
    return out


def _first_persistent_run(mask: np.ndarray, min_run_samples: int) -> Optional[Tuple[int, int]]:
    """Return the first True run that meets a minimum duration requirement."""
    for s, e in _contiguous_true_runs(mask):
        if (e - s + 1) >= min_run_samples:
            return s, e
    return None


def _last_persistent_run(mask: np.ndarray, min_run_samples: int) -> Optional[Tuple[int, int]]:
    """Return the last True run that meets a minimum duration requirement."""
    runs = _contiguous_true_runs(mask)
    for s, e in reversed(runs):
        if (e - s + 1) >= min_run_samples:
            return s, e
    return None

def _safe_nanmedian(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmedian(x))


def _safe_nanmean(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmean(x))


def _validate_onset_candidate(
    onset_idx: Optional[int],
    times_uniform: np.ndarray,
    extent: np.ndarray,
    energy: np.ndarray,
    stability_score: np.ndarray,
    core_extent: float,
    emergence_threshold: float,
    edge_guard_samples: int,
    context_samples: int,
) -> Tuple[bool, str]:
    """
    Validate a raw onset candidate.

    A true onset must:
    1. not be too close to the ROI start;
    2. have enough pre-context;
    3. show evidence of lower modulation before it;
    4. show sustained active vibrato after it.
    """
    if onset_idx is None:
        return False, "No onset candidate was found."

    n = len(times_uniform)
    if n == 0:
        return False, "Empty time series."

    if onset_idx < edge_guard_samples:
        return False, "Detected onset is too close to the start of the ROI."

    pre_start = max(0, onset_idx - context_samples)
    post_end = min(n, onset_idx + context_samples)

    if (onset_idx - pre_start) < max(3, context_samples // 2):
        return False, "Not enough pre-onset context is available inside the ROI."

    pre_extent_med = _safe_nanmedian(extent[pre_start:onset_idx])
    post_extent_med = _safe_nanmedian(extent[onset_idx:post_end])
    pre_energy_med = _safe_nanmedian(energy[pre_start:onset_idx])
    post_energy_med = _safe_nanmedian(energy[onset_idx:post_end])
    pre_stability_med = _safe_nanmedian(stability_score[pre_start:onset_idx])
    post_stability_med = _safe_nanmedian(stability_score[onset_idx:post_end])

    low_before = False
    if np.isfinite(emergence_threshold):
        low_before = low_before or (
            np.isfinite(pre_extent_med) and pre_extent_med < max(0.75 * emergence_threshold, 2.0)
        )
    low_before = low_before or (
        np.isfinite(pre_energy_med) and pre_energy_med < 0.18
    )
    low_before = low_before or (
        np.isfinite(pre_stability_med) and pre_stability_med < 0.35
    )

    active_after = False
    if np.isfinite(post_extent_med):
        if np.isfinite(core_extent):
            active_after = active_after or (post_extent_med >= max(0.55 * core_extent, 4.0))
        elif np.isfinite(emergence_threshold):
            active_after = active_after or (post_extent_med >= emergence_threshold)
    active_after = active_after or (
        np.isfinite(post_energy_med) and post_energy_med >= 0.20
    )
    active_after = active_after or (
        np.isfinite(post_stability_med) and post_stability_med >= 0.20
    )

    if not low_before:
        return False, "Pre-onset context does not show a clearly lower-modulation phase."
    if not active_after:
        return False, "Post-onset context does not show sustained active vibrato."

    return True, ""


def _validate_release_candidate(
    release_idx: Optional[int],
    times_uniform: np.ndarray,
    extent: np.ndarray,
    energy: np.ndarray,
    stable_mask: np.ndarray,
    core_extent: float,
    edge_guard_samples: int,
    context_samples: int,
    require_extent_drop: bool = True,
) -> Tuple[bool, str]:
    """
    Validate a raw release candidate.

    2.2.0 (require_extent_drop=True): the vibrato must actually weaken after
    the candidate (extent or modulation energy falls).  In 2.1.x "no longer
    stable" was accepted as weakening, so a crescendo counted as a release.

    A true release must:
    1. not be too close to the ROI end;
    2. have enough post-context;
    3. come after a more active/stable region;
    4. be followed by sustained weakening or destabilization.
    """
    if release_idx is None:
        return False, "No release candidate was found."

    n = len(times_uniform)
    if n == 0:
        return False, "Empty time series."

    if (n - 1 - release_idx) < edge_guard_samples:
        return False, "Detected release is too close to the end of the ROI."

    pre_start = max(0, release_idx - context_samples)
    post_end = min(n, release_idx + context_samples)

    if (post_end - release_idx) < max(3, context_samples // 2):
        return False, "Not enough post-release context is available inside the ROI."

    pre_extent_med = _safe_nanmedian(extent[pre_start:release_idx])
    post_extent_med = _safe_nanmedian(extent[release_idx:post_end])
    pre_energy_med = _safe_nanmedian(energy[pre_start:release_idx])
    post_energy_med = _safe_nanmedian(energy[release_idx:post_end])

    pre_stable_fraction = _safe_nanmean(np.asarray(stable_mask[pre_start:release_idx], dtype=float))
    post_stable_fraction = _safe_nanmean(np.asarray(stable_mask[release_idx:post_end], dtype=float))

    active_before = False
    if np.isfinite(core_extent):
        active_before = active_before or (
            np.isfinite(pre_extent_med) and pre_extent_med >= max(0.75 * core_extent, 4.0)
        )
    active_before = active_before or (
        np.isfinite(pre_energy_med) and pre_energy_med >= 0.20
    )
    active_before = active_before or (
        np.isfinite(pre_stable_fraction) and pre_stable_fraction >= 0.30
    )

    weakened_after = False
    if np.isfinite(core_extent):
        weakened_after = weakened_after or (
            np.isfinite(post_extent_med) and post_extent_med <= max(0.60 * core_extent, 3.0)
        )
    weakened_after = weakened_after or (
        np.isfinite(post_energy_med) and post_energy_med <= 0.18
    )
    if not require_extent_drop:
        weakened_after = weakened_after or (
            np.isfinite(post_stable_fraction) and post_stable_fraction <= 0.15
        )

    if not active_before:
        return False, "Pre-release context does not show a clearly active vibrato phase."
    if not weakened_after:
        return False, "Post-release context does not show sustained weakening or destabilization."

    return True, ""


def _build_phase_sequence_legacy(
    times_uniform: np.ndarray,
    energy: np.ndarray,
    stable_mask: np.ndarray,
    onset_idx: Optional[int],
    steady_run: Optional[Tuple[int, int]],
    release_idx: Optional[int],
    fs: float,
    min_phase_duration_s: float,
) -> List[DynamicPhase]:
    """
    Convert the state logic into a simplified phase timeline.

    The phase labeling is intentionally transparent and rule-based.
    """
    n = len(times_uniform)
    if n == 0:
        return []

    state = np.full(n, "partial_active", dtype=object)

    energy_present = np.isfinite(energy) & (energy >= 0.15)
    state[~energy_present] = "post_vibrato"

    if onset_idx is not None:
        state[:onset_idx] = "pre_vibrato"
        if steady_run is not None and onset_idx < steady_run[0]:
            state[onset_idx:steady_run[0]] = "onset_build"
        elif release_idx is not None and onset_idx < release_idx:
            state[onset_idx:release_idx] = "partial_active"
        else:
            state[onset_idx:] = "partial_active"

    if steady_run is not None:
        s0, s1 = steady_run
        state[s0:s1 + 1] = "steady"

    if release_idx is not None:
        if steady_run is not None and release_idx > steady_run[1]:
            state[release_idx:] = "release"
        elif onset_idx is None:
            state[release_idx:] = "release"

    # Any remaining high-energy but unstable points after stabilization are fragmented.
    unstable_active = energy_present & ~stable_mask
    if steady_run is not None:
        unstable_after_steady = unstable_active.copy()
        unstable_after_steady[:steady_run[0]] = False
        state[unstable_after_steady] = "fragmented"

    # Collapse contiguous states into phases.
    phases: List[DynamicPhase] = []
    min_phase_samples = max(1, int(round(float(min_phase_duration_s) * fs)))
    i = 0
    while i < n:
        label = state[i]
        j = i
        while j + 1 < n and state[j + 1] == label:
            j += 1
        if (j - i + 1) >= min_phase_samples:
            phases.append(
                DynamicPhase(
                    name=str(label),
                    start_idx=i,
                    end_idx=j,
                    start_time_s=float(times_uniform[i]),
                    end_time_s=float(times_uniform[j]),
                    duration_s=float(times_uniform[j] - times_uniform[i]),
                    color=_PHASE_COLORS.get(str(label), "#457b9d"),
                )
            )
        i = j + 1

    return phases


def _classify_excerpt_kind(
    onset_present: bool,
    offset_present: bool,
    steady_run: Optional[Tuple[int, int]],
    raw_onset_detected: bool = False,
    raw_release_detected: bool = False,
) -> str:
    """Assign a human-readable excerpt type with cropped-ROI awareness."""
    if onset_present and offset_present:
        return "full_episode"
    if onset_present and steady_run is not None and not offset_present:
        return "onset_to_steady_excerpt"
    if offset_present and steady_run is not None and not onset_present:
        return "steady_to_offset_excerpt"
    if steady_run is not None and not onset_present and not offset_present:
        if raw_onset_detected or raw_release_detected:
            return "cropped_steady_excerpt"
        return "steady_excerpt"
    if onset_present and not offset_present:
        return "partial_onset_excerpt"
    if offset_present and not onset_present:
        return "partial_release_excerpt"
    return "uncertain_excerpt"


def _compute_fragmentation_index_legacy(phases: List[DynamicPhase], stable_mask: np.ndarray) -> float:
    """
    Compute a 0-100 fragmentation index.

    Higher values mean the vibrato is more segmented or unstable over time.
    """
    if stable_mask.size == 0:
        return np.nan

    stable_runs = _contiguous_true_runs(stable_mask)
    n_stable_runs = len(stable_runs)
    n_phases = len(phases)
    unstable_fraction = 1.0 - (np.sum(stable_mask) / max(1, stable_mask.size))

    score = 25.0 * max(0, n_stable_runs - 1) + 10.0 * max(0, n_phases - 3) + 50.0 * unstable_fraction
    return float(np.clip(score, 0.0, 100.0))


def _compute_stability_index(
    stable_cv_rate_percent: float,
    stable_cv_extent_percent: float,
    fragmentation_index: float,
    nan_without_stable_region: bool = True,
) -> float:
    """
    Compute a 0-100 stability index.

    Higher values mean the vibrato is more stable in its steady state and less
    fragmented over the excerpt.

    2.2.0: without a stable region (both CVs missing) the index is NaN.  In
    2.1.x it was then 100 - fragmentation, which gave 50 or 100 for an
    excerpt with no stable vibrato (nan_without_stable_region=False).
    """
    if nan_without_stable_region and not (np.isfinite(stable_cv_rate_percent) or np.isfinite(stable_cv_extent_percent)):
        return np.nan
    # VibratoScope 2.1.0: a missing term is omitted and the remaining weights
    # are renormalized, as in the integrated layer.  It previously counted as
    # the worst possible value (0).
    terms = [
        (1.0 - np.clip(stable_cv_rate_percent / 20.0, 0.0, 1.0), 0.40, stable_cv_rate_percent),
        (1.0 - np.clip(stable_cv_extent_percent / 35.0, 0.0, 1.0), 0.35, stable_cv_extent_percent),
        (1.0 - np.clip(fragmentation_index / 100.0, 0.0, 1.0), 0.25, fragmentation_index),
    ]
    used = [(value, weight) for value, weight, source in terms if np.isfinite(source)]
    if not used:
        return np.nan
    total_weight = sum(weight for _, weight in used)
    score = sum(value * weight for value, weight in used) / total_weight
    return float(np.clip(score * 100.0, 0.0, 100.0))


def _compute_drift_rate_legacy(times_uniform: np.ndarray, reference_pitch_hz: np.ndarray) -> float:
    """
    Estimate the slow pitch-drift rate in cents / second.
    """
    times_uniform = _as_float_array(times_uniform)
    reference_pitch_hz = _as_float_array(reference_pitch_hz)
    valid = np.isfinite(times_uniform) & np.isfinite(reference_pitch_hz) & (reference_pitch_hz > 0)
    if np.sum(valid) < 3:
        return np.nan

    t = times_uniform[valid]
    cents = 1200.0 * np.log2(reference_pitch_hz[valid] / np.nanmedian(reference_pitch_hz[valid]))
    if t[-1] <= t[0]:
        return np.nan
    coeffs = np.polyfit(t, cents, 1)
    return float(coeffs[0])


def _generate_teacher_feedback(
    excerpt_kind: str,
    onset_present: bool,
    offset_present: bool,
    emergence_time_s: float,
    stabilization_time_s: float,
    release_time_s: float,
    stable_mean_rate_hz: float,
    stable_mean_extent_cents: float,
    stable_cv_rate_percent: float,
    stable_cv_extent_percent: float,
    fragmentation_index: float,
    stability_index: float,
    amplitude_coupling_label: str,
    amplitude_coupling_r: float,
    duration_s: float,
    boundary_caution: str = "",
    style: str = "pedagogical",
) -> Tuple[str, List[str], List[str]]:
    """
    Convert dynamics measurements into plain-English teacher feedback.

    ``emergence_time_s`` is compared with fractions of ``duration_s``, so it
    must be measured from the start of the excerpt.
    """
    lines: List[str] = []
    notes: List[str] = []

    if excerpt_kind == "no_vibrato_detected":
        lines.append("No vibrato was detected in this selection: the pitch modulation stays below the minimum half-extent.")
    elif excerpt_kind == "cropped_steady_excerpt":
        lines.append("This selection looks like a cropped steady vibrato excerpt rather than a full vibrato event.")
        lines.append("The ROI seems to begin and/or end inside already-active vibrato, so onset and release should be interpreted cautiously.")
    elif excerpt_kind == "steady_excerpt":
        lines.append("This selection looks like a stable vibrato excerpt without a clear onset or offset.")
        notes.append("Interpret onset and release measures cautiously because the ROI seems to start inside an already-established vibrato.")
    elif excerpt_kind == "full_episode":
        lines.append("This selection appears to contain the full vibrato event, including development and release.")
    elif excerpt_kind == "onset_to_steady_excerpt":
        lines.append("This selection appears to contain vibrato onset and steady state, but not a complete release.")
    elif excerpt_kind == "steady_to_offset_excerpt":
        lines.append("This selection appears to contain steady-state vibrato and release, but not the full onset.")
    elif excerpt_kind == "partial_onset_excerpt":
        lines.append("This selection contains the beginning of vibrato activity, but not the full event.")
    elif excerpt_kind == "partial_release_excerpt":
        lines.append("This selection contains the end of a vibrato event, but not the full onset.")
    else:
        lines.append("This selection contains only a partial vibrato behavior, so the interpretation should stay descriptive rather than absolute.")

    if boundary_caution:
        notes.append(boundary_caution)

    if onset_present and np.isfinite(emergence_time_s):
        if duration_s > 0 and emergence_time_s <= 0.15 * duration_s:
            lines.append("The vibrato appears early in the selected phrase.")
        elif duration_s > 0 and emergence_time_s >= 0.35 * duration_s:
            lines.append("The vibrato appears relatively late in the selected phrase.")
        else:
            lines.append("The vibrato emerges after a short preparation period.")

    if onset_present and np.isfinite(stabilization_time_s):
        if stabilization_time_s >= 0.35:
            lines.append("The vibrato emerges, but it takes time to stabilize.")
        elif stabilization_time_s >= 0.18:
            lines.append("The vibrato stabilizes after a moderate build period.")
        else:
            lines.append("The vibrato stabilizes quickly once it appears.")

    if np.isfinite(stable_cv_rate_percent) and np.isfinite(stable_cv_extent_percent):
        if stable_cv_rate_percent <= 6.0 and stable_cv_extent_percent >= 14.0:
            lines.append("The main instability seems to be vibrato width rather than vibrato speed.")
        elif stable_cv_rate_percent >= 10.0 and stable_cv_extent_percent <= 12.0:
            lines.append("The main instability seems to be vibrato speed rather than vibrato width.")
        elif stable_cv_rate_percent >= 10.0 and stable_cv_extent_percent >= 16.0:
            lines.append("Both vibrato speed and vibrato width appear unstable in the steady region.")
        else:
            lines.append("The steady-state vibrato is reasonably balanced in both rate and extent.")

    if np.isfinite(fragmentation_index):
        if fragmentation_index >= 60.0:
            lines.append("The vibrato behavior is fragmented, with several unstable or interrupted phases.")
        elif fragmentation_index >= 35.0:
            lines.append("The vibrato shows some internal fragmentation or transition-rich behavior.")

    if np.isfinite(stability_index):
        if stability_index >= 75.0:
            lines.append("The steady-state portion is highly stable.")
        elif stability_index >= 55.0:
            lines.append("The steady-state portion is moderately stable.")
        elif stability_index < 40.0:
            lines.append("The vibrato does not fully settle into a strong steady-state pattern.")

    if offset_present and np.isfinite(release_time_s):
        if np.isfinite(stability_index) and stability_index >= 60.0 and np.isfinite(fragmentation_index) and fragmentation_index >= 35.0:
            lines.append("The singer reaches a stable vibrato, but the release phase becomes fragmented.")
        else:
            lines.append("A distinct release phase is present near the end of the selection.")

    if amplitude_coupling_label != "not_available":
        label_text = amplitude_coupling_label.replace("_", " ")

        if "weak" in amplitude_coupling_label:
            lines.append(
                "F0 modulation and the observed RMS amplitude envelope show only "
                "weak linear association."
            )
        elif "moderate" in amplitude_coupling_label:
            if "inverse" in amplitude_coupling_label:
                lines.append(
                    "F0 modulation and the observed RMS amplitude envelope show a "
                    "moderate inverse linear association."
                )
            else:
                lines.append(
                    "F0 modulation and the observed RMS amplitude envelope show a "
                    "moderate positive linear association."
                )
        elif "strong" in amplitude_coupling_label:
            if "inverse" in amplitude_coupling_label:
                lines.append(
                    "F0 modulation and the observed RMS amplitude envelope show a "
                    "strong inverse linear association."
                )
            else:
                lines.append(
                    "F0 modulation and the observed RMS amplitude envelope show a "
                    "strong positive linear association."
                )
        else:
            lines.append(
                f"Observed RMS-envelope FM/AM linear association: {label_text}."
            )

        lines.append(
            "This observed RMS-envelope coupling should not be interpreted by itself "
            "as proof of active amplitude vibrato."
        )

        if np.isfinite(amplitude_coupling_r):
            notes.append(
                f"Observed RMS-envelope FM/AM correlation: r = {amplitude_coupling_r:.3f}"
            )

    if np.isfinite(stability_index) and np.isfinite(fragmentation_index):
        if stability_index >= 75.0 and fragmentation_index < 25.0:
            dynamic_label = "stable_dynamic_vibrato"
        elif stability_index >= 55.0 and fragmentation_index < 45.0:
            dynamic_label = "moderately_stable_vibrato"
        elif fragmentation_index >= 60.0:
            dynamic_label = "fragmented_or_transition_rich_vibrato"
        else:
            dynamic_label = "partially_stable_vibrato"
    else:
        dynamic_label = "undetermined_dynamic_profile"

    if np.isfinite(stable_mean_rate_hz):
        notes.append(f"Stable mean rate: {stable_mean_rate_hz:.2f} Hz")
    if np.isfinite(stable_mean_extent_cents):
        notes.append(f"Stable mean extent: {stable_mean_extent_cents:.2f} cents")
    if np.isfinite(stable_cv_rate_percent):
        notes.append(f"Stable CV rate: {stable_cv_rate_percent:.2f}%")
    if np.isfinite(stable_cv_extent_percent):
        notes.append(f"Stable CV extent: {stable_cv_extent_percent:.2f}%")

    if style == "technical":
        lines = [f"Excerpt type: {excerpt_kind.replace('_', ' ')}.", *lines]

    return dynamic_label, lines, notes


def _analyze_vibrato_dynamics_legacy(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    audio_signal: Optional[np.ndarray] = None,
    sr: Optional[float] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> VibratoDynamicsResult:
    """
    VibratoScope 2.1.x analysis, kept unchanged for
    dynamics_2_2_corrections=False (see analyze_vibrato_dynamics).
    """
    opts = dict(VIBRATO_DYNAMICS_DEFAULTS)
    if options:
        opts.update(options)

    fs = float(opts["resample_fs"])
    dyn = extract_vibrato_dynamics(
        times=times,
        pitch_hz=pitch_hz,
        audio_signal=audio_signal,
        sr=sr,
        options=opts,
    )

    t = dyn["times_uniform"]
    extent = dyn["dynamic_extent_cents"]
    rate = dyn["dynamic_rate_hz"]
    rfc = dyn["dynamic_rfc_cents_per_s"]
    abs_rfc = dyn["dynamic_abs_rfc_cents_per_s"]
    energy = dyn["modulation_energy"]

    # Build stable mask.
    stable_mask, stable_info = _build_stable_mask(
        extent=extent,
        rate=rate,
        energy=energy,
        fs=fs,
        stable_extent_tol_ratio=float(opts["stable_extent_tolerance_ratio"]),
        stable_rate_tol_ratio=float(opts["stable_rate_tolerance_ratio"]),
        min_stable_duration_s=float(opts["min_stable_duration_s"]),
        merge_short_gaps_s=float(opts["merge_short_gaps_s"]),
    )

    stability_score = _compute_stability_score(extent, rate, stable_info)

    # Define onset and release candidate masks.
    min_emergence_samples = max(1, int(round(float(opts["min_emergence_duration_s"]) * fs)))
    core_extent = float(stable_info.get("core_extent", np.nan))
    core_rate = float(stable_info.get("core_rate", np.nan))

    if not np.isfinite(core_rate) or core_rate <= 0:
        core_rate = _safe_nanmedian(rate)

    if np.isfinite(core_rate) and core_rate > 0:
        edge_guard_s = max(float(opts["edge_guard_min_s"]), float(opts["edge_guard_cycles"]) / core_rate)
    else:
        edge_guard_s = max(float(opts["edge_guard_min_s"]), float(opts["excerpt_context_s"]))

    edge_guard_samples = max(1, int(round(edge_guard_s * fs)))
    context_samples = max(edge_guard_samples, int(round(float(opts["excerpt_context_s"]) * fs)))

    emergence_ratio = float(opts["emergence_ratio"])
    emergence_threshold = core_extent * emergence_ratio if np.isfinite(core_extent) else np.nan

    emergence_mask = np.isfinite(extent) & np.isfinite(energy)
    if np.isfinite(emergence_threshold):
        emergence_mask &= (extent >= emergence_threshold) & (energy >= 0.15)
    else:
        emergence_mask &= (energy >= 0.25)

    emergence_run = _first_persistent_run(emergence_mask, min_emergence_samples)
    steady_run = _find_longest_run(stable_mask)

    onset_candidate_time_s = np.nan
    onset_present = False
    emergence_time_s = np.nan
    onset_stabilization_time_s = np.nan
    onset_idx: Optional[int] = None

    boundary_notes: List[str] = []

    if emergence_run is not None:
        onset_idx_candidate = int(emergence_run[0])
        onset_candidate_time_s = float(t[onset_idx_candidate])

        onset_valid, onset_reason = _validate_onset_candidate(
            onset_idx=onset_idx_candidate,
            times_uniform=t,
            extent=extent,
            energy=energy,
            stability_score=stability_score,
            core_extent=core_extent,
            emergence_threshold=emergence_threshold,
            edge_guard_samples=edge_guard_samples,
            context_samples=context_samples,
        )

        if steady_run is not None and onset_idx_candidate >= steady_run[0]:
            onset_valid = False
            if not onset_reason:
                onset_reason = "Detected onset occurs inside or after the stable region."

        if onset_valid:
            onset_present = True
            onset_idx = onset_idx_candidate
            emergence_time_s = float(t[onset_idx_candidate])
            if steady_run is not None and onset_idx_candidate < steady_run[0]:
                onset_stabilization_time_s = float(t[steady_run[0]] - t[onset_idx_candidate])
        else:
            if onset_reason:
                boundary_notes.append(onset_reason)

    steady_start_s = np.nan
    steady_end_s = np.nan
    if steady_run is not None:
        steady_start_s = float(t[steady_run[0]])
        steady_end_s = float(t[steady_run[1]])

    # Release detection
    offset_present = False
    release_candidate_time_s = np.nan
    release_idx: Optional[int] = None
    release_start_s = np.nan
    release_end_s = np.nan
    release_destabilization_time_s = np.nan
    raw_release_run = None

    if steady_run is not None:
        after_steady = np.arange(len(t)) > int(steady_run[1])
        if np.any(after_steady):
            release_energy_threshold = float(opts["release_energy_ratio"]) * core_extent if np.isfinite(core_extent) else np.nan
            release_mask = after_steady & np.isfinite(extent)

            if np.isfinite(release_energy_threshold):
                release_mask &= (extent <= release_energy_threshold) | (~stable_mask)
            else:
                release_mask &= ~stable_mask

            raw_release_run = _first_persistent_run(release_mask, max(1, int(round(0.08 * fs))))
            if raw_release_run is not None:
                release_idx_candidate = int(raw_release_run[0])
                release_candidate_time_s = float(t[release_idx_candidate])

                release_valid, release_reason = _validate_release_candidate(
                    release_idx=release_idx_candidate,
                    times_uniform=t,
                    extent=extent,
                    energy=energy,
                    stable_mask=stable_mask,
                    core_extent=core_extent,
                    edge_guard_samples=edge_guard_samples,
                    context_samples=context_samples,
                    require_extent_drop=False,
                )

                if release_idx_candidate <= steady_run[1]:
                    release_valid = False
                    if not release_reason:
                        release_reason = "Detected release occurs before the stable region ends."

                if release_valid:
                    release_idx = release_idx_candidate
                    offset_present = True
                    release_start_s = float(t[release_idx_candidate])
                    release_end_s = float(t[raw_release_run[1]])
                    release_destabilization_time_s = float(t[release_idx_candidate] - t[steady_run[1]])
                else:
                    if release_reason:
                        boundary_notes.append(release_reason)

    boundary_caution = ""
    if boundary_notes:
        unique_notes = []
        for note in boundary_notes:
            if note not in unique_notes:
                unique_notes.append(note)
        boundary_caution = " ".join(unique_notes)

    excerpt_kind = _classify_excerpt_kind(
        onset_present=onset_present,
        offset_present=offset_present,
        steady_run=steady_run,
        raw_onset_detected=emergence_run is not None,
        raw_release_detected=raw_release_run is not None,
    )

    phases = _build_phase_sequence(
        times_uniform=t,
        energy=energy,
        stable_mask=stable_mask,
        onset_idx=onset_idx if onset_present else None,
        steady_run=steady_run,
        release_idx=release_idx if offset_present else None,
        fs=fs,
        min_phase_duration_s=float(opts["min_phase_duration_s"]),
    )

    # Stable-region summary metrics.
    if steady_run is not None:
        s0, s1 = steady_run
        stats_mask = np.zeros(len(t), dtype=bool)
        stats_mask[s0:s1 + 1] = True
    else:
        stats_mask = np.asarray(stable_mask, dtype=bool).copy()
    # 2.1.0: the analytic-signal envelope and phase carry transients within
    # roughly two vibrato cycles of the excerpt edges.  Those samples are
    # already distrusted for onset/release detection (edge guard); they are
    # now also left out of the stable-region summary statistics whenever
    # enough interior samples remain.
    if bool(opts.get("stable_stats_exclude_edge_guard", True)):
        interior = np.zeros(len(t), dtype=bool)
        if len(t) > 2 * edge_guard_samples:
            interior[edge_guard_samples:len(t) - edge_guard_samples] = True
        min_keep = max(3, int(round(float(opts["min_stable_duration_s"]) * fs)))
        if np.sum(stats_mask & interior) >= min_keep:
            stats_mask &= interior
    stable_extent = extent[stats_mask]
    stable_rate = rate[stats_mask]
    stable_rfc = rfc[stats_mask]
    stable_abs_rfc = abs_rfc[stats_mask]

    stable_mean_rate = float(np.nanmean(stable_rate)) if np.any(np.isfinite(stable_rate)) else np.nan
    stable_mean_extent = float(np.nanmean(stable_extent)) if np.any(np.isfinite(stable_extent)) else np.nan
    stable_cv_rate = _cv_percent(stable_rate)
    stable_cv_extent = _cv_percent(stable_extent)
    stable_rate_sd = float(np.nanstd(stable_rate, ddof=1)) if np.sum(np.isfinite(stable_rate)) >= 2 else np.nan
    stable_extent_sd = float(np.nanstd(stable_extent, ddof=1)) if np.sum(np.isfinite(stable_extent)) >= 2 else np.nan

    stable_mean_abs_rfc = float(np.nanmean(stable_abs_rfc)) if np.any(np.isfinite(stable_abs_rfc)) else np.nan
    stable_peak_abs_rfc = float(np.nanmax(stable_abs_rfc)) if np.any(np.isfinite(stable_abs_rfc)) else np.nan
    stable_cv_rfc = _cv_percent(stable_abs_rfc)

    rise_rfc = stable_rfc[np.isfinite(stable_rfc) & (stable_rfc > 0)]
    fall_rfc = np.abs(stable_rfc[np.isfinite(stable_rfc) & (stable_rfc < 0)])
    stable_rise_mean_rfc = float(np.nanmean(rise_rfc)) if rise_rfc.size > 0 else np.nan
    stable_fall_mean_rfc = float(np.nanmean(fall_rfc)) if fall_rfc.size > 0 else np.nan
    if np.isfinite(stable_rise_mean_rfc) and np.isfinite(stable_fall_mean_rfc) and max(stable_rise_mean_rfc, stable_fall_mean_rfc) > 0:
        stable_rfc_symmetry = float(100.0 * min(stable_rise_mean_rfc, stable_fall_mean_rfc) / max(stable_rise_mean_rfc, stable_fall_mean_rfc))
    else:
        stable_rfc_symmetry = np.nan

    fragmentation_index = _compute_fragmentation_index(phases, stable_mask)
    stability_index = _compute_stability_index(stable_cv_rate, stable_cv_extent, fragmentation_index,
                                               nan_without_stable_region=False)
    drift_rate = _compute_drift_rate_legacy(t, dyn["reference_pitch_hz"])

    dynamic_range_extent = (
        float(np.nanpercentile(extent[np.isfinite(extent)], 95) - np.nanpercentile(extent[np.isfinite(extent)], 5))
        if np.sum(np.isfinite(extent)) >= 5 else np.nan
    )
    dynamic_range_rate = (
        float(np.nanpercentile(rate[np.isfinite(rate)], 95) - np.nanpercentile(rate[np.isfinite(rate)], 5))
        if np.sum(np.isfinite(rate)) >= 5 else np.nan
    )

    # ------------------------------------------------------------------
    # Phase-sensitive extensions
    # ------------------------------------------------------------------
    initial_phase_metrics = _compute_initial_phase_and_polarity_legacy(
        times_uniform=t,
        vibrato_component=dyn["vibrato_component_cents"],
        phase_unwrapped_rad=dyn["vibrato_phase_rad"],
        dynamic_rfc_cents_per_s=rfc,
        modulation_energy=energy,
        onset_idx=onset_idx if onset_present else None,
        fs=fs,
        window_s=float(opts["initial_polarity_window_s"]),
        active_energy_threshold=float(opts["phase_active_energy_threshold"]),
    )

    # 2.1.0: for a periodic non-sinusoidal waveform the raw instantaneous
    # rate oscillates within every cycle, which the slip detector counted as
    # phase discontinuity.  A one-period average of the raw rate keeps the
    # phase advance of each cycle (a slip still changes it) but removes the
    # within-cycle ripple caused by waveform shape.
    # The reference for slip detection is then a running median of that
    # cycle-averaged rate over five periods, which follows gradual rate
    # change but not an isolated slip.  A half-cycle slip raises the
    # one-period mean rate by 50%, hence the 0.40 relative default.
    raw_rate_for_slips = dyn["instantaneous_rate_raw_hz"]
    slip_reference_rate = rate
    if dyn.get("savgol_rate_for_slips_hz") is not None:
        # period_synchronous_tracks: phase-slip continuity as in 2.0.3.
        slip_reference_rate = dyn["savgol_rate_for_slips_hz"]
    elif bool(opts.get("cycle_synchronous_smoothing", True)):
        valid_raw = np.isfinite(raw_rate_for_slips)
        period_samples = _cycle_period_samples(raw_rate_for_slips, valid_raw, fs, opts)
        if period_samples >= 3:
            raw_rate_for_slips = _nan_moving_average(raw_rate_for_slips, period_samples)
            median_window = 5 * period_samples + (1 - (5 * period_samples) % 2)
            slip_reference_rate = _rolling_nanmedian(raw_rate_for_slips, median_window)
            # Analytic-signal edge transients are not phase slips.
            if len(raw_rate_for_slips) > 2 * edge_guard_samples:
                raw_rate_for_slips = raw_rate_for_slips.copy()
                raw_rate_for_slips[:edge_guard_samples] = np.nan
                raw_rate_for_slips[len(raw_rate_for_slips) - edge_guard_samples:] = np.nan

    phase_continuity_metrics = _compute_phase_continuity_metrics(
        phase_unwrapped_rad=dyn["vibrato_phase_rad"],
        instantaneous_rate_raw_hz=raw_rate_for_slips,
        dynamic_rate_hz=slip_reference_rate,
        modulation_energy=energy,
        times_uniform=t,
        fs=fs,
        active_energy_threshold=float(opts["phase_active_energy_threshold"]),
        slip_abs_hz=float(opts["phase_slip_rate_deviation_hz"]),
        slip_relative_deviation=float(opts["phase_slip_relative_deviation"]),
    )

    phase_slip_continuity = float(
        phase_continuity_metrics.get(
            "phase_slip_continuity_index",
            phase_continuity_metrics.get("phase_continuity_index", np.nan),
        )
    )

    phase_dynamic_continuity, phase_dynamic_label = _compute_phase_dynamic_continuity(
        phase_slip_continuity_index=phase_slip_continuity,
        stability_index=stability_index,
        fragmentation_index=fragmentation_index,
        weight_phase_slip=float(opts["phase_dynamic_weight_phase_slip"]),
        weight_stability=float(opts["phase_dynamic_weight_stability"]),
        weight_fragmentation=float(opts["phase_dynamic_weight_fragmentation"]),
    )

    excursion_metrics = _compute_excursion_asymmetry_metrics(
        vibrato_component=dyn["vibrato_component_cents"],
        stable_mask=stable_mask,
        modulation_energy=energy,
        fs=fs,
        min_prominence_cents=float(opts["excursion_prominence_cents"]),
        balance_threshold_percent=float(opts["excursion_balance_threshold_percent"]),
        active_energy_threshold=float(opts["phase_active_energy_threshold"]),
    )

    amfm_phase_metrics = _compute_amfm_phase_metrics(
        fm_component=dyn["vibrato_component_cents"],
        am_component=dyn["amplitude_component_db"],
        modulation_energy=energy,
        active_energy_threshold=float(opts["phase_active_energy_threshold"]),
    )

    duration_s = float(t[-1] - t[0]) if len(t) >= 2 else np.nan
    dynamic_label, feedback_lines, technical_notes = _generate_teacher_feedback(
        excerpt_kind=excerpt_kind,
        onset_present=onset_present,
        offset_present=offset_present,
        emergence_time_s=emergence_time_s,
        stabilization_time_s=onset_stabilization_time_s,
        release_time_s=release_destabilization_time_s,
        stable_mean_rate_hz=stable_mean_rate,
        stable_mean_extent_cents=stable_mean_extent,
        stable_cv_rate_percent=stable_cv_rate,
        stable_cv_extent_percent=stable_cv_extent,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        amplitude_coupling_label=str(dyn["amplitude_coupling_label"]),
        amplitude_coupling_r=float(dyn["amplitude_coupling_r"]) if np.isfinite(dyn["amplitude_coupling_r"]) else np.nan,
        duration_s=duration_s,
        boundary_caution=boundary_caution,
        style=str(opts.get("feedback_style", "pedagogical")),
    )

    # Add concise notes about the new phase-sensitive descriptors.
    initial_polarity = str(initial_phase_metrics.get("initial_polarity", "not_available"))
    if initial_polarity != "not_available":
        technical_notes.append(f"Initial vibrato polarity: {initial_polarity}")

    phase_continuity = float(
        phase_continuity_metrics.get(
            "phase_slip_continuity_index",
            phase_continuity_metrics.get("phase_continuity_index", np.nan),
        )
    )
    if np.isfinite(phase_continuity):
        technical_notes.append(f"Phase-slip continuity index: {phase_continuity:.2f}/100")

    if np.isfinite(phase_dynamic_continuity):
        technical_notes.append(
            f"Phase-dynamic continuity index: {phase_dynamic_continuity:.2f}/100 "
            f"({phase_dynamic_label.replace('_', ' ')})"
        )

    excursion_label = str(excursion_metrics.get("excursion_balance_label", "not_available"))
    excursion_asym = float(excursion_metrics.get("excursion_asymmetry_percent", np.nan))
    if excursion_label != "not_available" and np.isfinite(excursion_asym):
        technical_notes.append(f"Upper/lower excursion balance: {excursion_label} ({excursion_asym:.2f}%)")

    if np.isfinite(float(dyn["amplitude_coupling_r"])):
        technical_notes.append(
            f"FM-AM correlation: r = {float(dyn['amplitude_coupling_r']):.3f} "
            f"({str(dyn['amplitude_coupling_label']).replace('_', ' ')})"
        )

    amfm_plv = float(amfm_phase_metrics.get("amfm_phase_locking_value", np.nan))
    if np.isfinite(amfm_plv):
        technical_notes.append(
            f"AM/FM phase-locking value: {amfm_plv:.3f} "
            f"({str(amfm_phase_metrics.get('amfm_phase_stability_label', 'not_available')).replace('_', ' ')})"
        )

    return VibratoDynamicsResult(
        times_uniform=t,
        pitch_uniform_hz=dyn["pitch_uniform_hz"],
        reference_pitch_hz=dyn["reference_pitch_hz"],
        residual_cents=dyn["residual_cents"],
        vibrato_component_cents=dyn["vibrato_component_cents"],
        dynamic_extent_cents=extent,
        dynamic_rate_hz=rate,
        dynamic_rfc_cents_per_s=rfc,
        dynamic_abs_rfc_cents_per_s=abs_rfc,
        modulation_energy=energy,
        stability_score=stability_score,
        stable_mask=stable_mask,
        vibrato_phase_rad=dyn["vibrato_phase_rad"],
        vibrato_phase_wrapped_rad=dyn["vibrato_phase_wrapped_rad"],
        instantaneous_rate_raw_hz=dyn["instantaneous_rate_raw_hz"],
        initial_phase_rad=float(initial_phase_metrics.get("initial_phase_rad", np.nan)),
        initial_phase_degrees=float(initial_phase_metrics.get("initial_phase_degrees", np.nan)),
        initial_polarity=str(initial_phase_metrics.get("initial_polarity", "not_available")),
        phase_continuity_index=float(
            phase_continuity_metrics.get(
                "phase_continuity_index",
                phase_continuity_metrics.get("phase_slip_continuity_index", np.nan),
            )
        ),
        phase_slip_continuity_index=float(
            phase_continuity_metrics.get(
                "phase_slip_continuity_index",
                phase_continuity_metrics.get("phase_continuity_index", np.nan),
            )
        ),
        phase_slip_count=int(phase_continuity_metrics.get("phase_slip_count", 0)),
        phase_slip_rate_per_s=float(phase_continuity_metrics.get("phase_slip_rate_per_s", np.nan)),
        phase_slip_fraction=float(phase_continuity_metrics.get("phase_slip_fraction", np.nan)),
        phase_dynamic_continuity_index=phase_dynamic_continuity,
        phase_dynamic_continuity_label=phase_dynamic_label,
        upper_excursion_mean_cents=float(excursion_metrics.get("upper_excursion_mean_cents", np.nan)),
        lower_excursion_mean_cents=float(excursion_metrics.get("lower_excursion_mean_cents", np.nan)),
        excursion_asymmetry_percent=float(excursion_metrics.get("excursion_asymmetry_percent", np.nan)),
        excursion_balance_label=str(excursion_metrics.get("excursion_balance_label", "not_available")),
        amplitude_rms_db=dyn["amplitude_rms_db"],
        amplitude_component_db=dyn["amplitude_component_db"],
        amplitude_coupling_r=float(dyn["amplitude_coupling_r"]) if np.isfinite(dyn["amplitude_coupling_r"]) else np.nan,
        amplitude_coupling_lag_s=float(dyn["amplitude_coupling_lag_s"]) if np.isfinite(dyn["amplitude_coupling_lag_s"]) else np.nan,
        amplitude_coupling_label=str(dyn["amplitude_coupling_label"]),
        amfm_phase_lag_rad=float(amfm_phase_metrics.get("amfm_phase_lag_rad", np.nan)),
        amfm_phase_lag_degrees=float(amfm_phase_metrics.get("amfm_phase_lag_degrees", np.nan)),
        amfm_phase_locking_value=float(amfm_phase_metrics.get("amfm_phase_locking_value", np.nan)),
        amfm_phase_stability_label=str(amfm_phase_metrics.get("amfm_phase_stability_label", "not_available")),
        excerpt_kind=excerpt_kind,
        onset_present=onset_present,
        offset_present=offset_present,
        boundary_caution=boundary_caution,
        onset_candidate_time_s=onset_candidate_time_s,
        release_candidate_time_s=release_candidate_time_s,
        vibrato_emergence_time_s=emergence_time_s,
        onset_stabilization_time_s=onset_stabilization_time_s,
        steady_start_time_s=steady_start_s,
        steady_end_time_s=steady_end_s,
        release_start_time_s=release_start_s,
        release_end_time_s=release_end_s,
        release_destabilization_time_s=release_destabilization_time_s,
        stable_mean_rate_hz=stable_mean_rate,
        stable_mean_extent_cents=stable_mean_extent,
        stable_cv_rate_percent=stable_cv_rate,
        stable_cv_extent_percent=stable_cv_extent,
        stable_rate_sd_hz=stable_rate_sd,
        stable_extent_sd_cents=stable_extent_sd,
        drift_rate_cents_per_s=drift_rate,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        dynamic_range_extent_cents=dynamic_range_extent,
        dynamic_range_rate_hz=dynamic_range_rate,
        stable_mean_abs_rfc_cents_per_s=stable_mean_abs_rfc,
        stable_peak_abs_rfc_cents_per_s=stable_peak_abs_rfc,
        stable_cv_rfc_percent=stable_cv_rfc,
        stable_rise_mean_rfc_cents_per_s=stable_rise_mean_rfc,
        stable_fall_mean_rfc_cents_per_s=stable_fall_mean_rfc,
        stable_rfc_symmetry_percent=stable_rfc_symmetry,
        dynamic_label=dynamic_label,
        teacher_feedback_lines=feedback_lines,
        technical_notes=technical_notes,
        phases=phases,
    )


# -----------------------------------------------------------------------------
# VibratoScope 2.2.0: corrected interpretation helpers
# -----------------------------------------------------------------------------


def _vibrato_present_runs(
    extent: np.ndarray,
    presence_threshold: float,
    min_break_samples: int,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Samples where vibrato is present and the continuous runs they form.

    Present = half-extent at or above the presence threshold.  A break is a
    stretch without vibrato (half-extent below the threshold, or an unvoiced
    gap) longer than ``min_break_samples``; shorter stretches are bridged.
    """
    extent = _as_float_array(extent)
    if not np.isfinite(presence_threshold):
        return np.zeros(extent.size, dtype=bool), []
    present = np.isfinite(extent) & (extent >= float(presence_threshold))
    merged = _merge_short_false_gaps(present, max_gap_samples=int(max(0, min_break_samples)))
    return present, _contiguous_true_runs(merged)


def _compute_fragmentation_index(
    phases: List[DynamicPhase],
    stable_mask: np.ndarray,
    extent: Optional[np.ndarray] = None,
    presence_threshold: float = np.nan,
    min_break_samples: int = 8,
) -> float:
    """
    Fragmentation of the vibrato, 0-100 (VibratoScope 2.2.0 definition).

    The vibrato is cut into continuous runs by its interruptions (stretches
    without vibrato, or unvoiced gaps, longer than ``min_break_samples``).
    With run lengths L_i the index is 100 * (1 - sum(L_i^2) / (sum L_i)^2),
    that is 100 * (1 - 1 / N_eff) where N_eff is the effective number of
    pieces: 0 for one uninterrupted vibrato, 50 for two equal pieces, 67
    for three, 75 for four, towards 100 for many short bursts.  It is the
    probability, in percent, that two instants of vibrato do not belong to
    the same uninterrupted run.

    It is not affected by how much straight tone surrounds the vibrato
    (reported separately as the straight-tone share) nor by rate or extent
    variability inside a run.  NaN when there is no vibrato.

    Without ``extent`` the 2.1.x formula is used (see
    _compute_fragmentation_index_legacy).
    """
    if extent is None:
        return _compute_fragmentation_index_legacy(phases, stable_mask)
    _, runs = _vibrato_present_runs(extent, presence_threshold, min_break_samples)
    if not runs:
        return np.nan
    lengths = np.array([e - s + 1 for s, e in runs], dtype=float)
    return float(np.clip(100.0 * (1.0 - np.sum(lengths ** 2) / np.sum(lengths) ** 2), 0.0, 100.0))


def _build_phase_sequence(
    times_uniform: np.ndarray,
    energy: np.ndarray,
    stable_mask: np.ndarray,
    onset_idx: Optional[int],
    steady_run: Optional[Tuple[int, int]],
    release_idx: Optional[int],
    fs: float,
    min_phase_duration_s: float,
    extent: Optional[np.ndarray] = None,
    presence_threshold: float = np.nan,
    release_end_idx: Optional[int] = None,
) -> List[DynamicPhase]:
    """
    Convert the state logic into a phase timeline (VibratoScope 2.2.0).

    States:
    - not_analyzed: unvoiced gap, trimmed segment edge, or segment too short;
    - pre_vibrato / post_vibrato: no vibrato before the first / after the
      last sample with vibrato;
    - interrupted: no vibrato between two stretches of vibrato;
    - no_vibrato: the excerpt has no vibrato at all;
    - steady: stable samples;
    - onset_build: validated emergence up to the first stable sample;
    - release: validated release start up to extinction;
    - fragmented: vibrato present but not stable, between two stable runs;
    - partial_active: vibrato present but not stable, elsewhere.

    Without ``extent`` the 2.1.x labelling is used.
    """
    if extent is None:
        return _build_phase_sequence_legacy(
            times_uniform, energy, stable_mask, onset_idx, steady_run, release_idx, fs, min_phase_duration_s)

    n = len(times_uniform)
    if n == 0:
        return []
    extent = _as_float_array(extent)
    stable_mask = np.asarray(stable_mask, dtype=bool)
    finite = np.isfinite(extent)
    state = np.full(n, "not_analyzed", dtype=object)

    if not np.isfinite(presence_threshold):
        state[finite] = "no_vibrato"
    else:
        present = finite & (extent >= float(presence_threshold))
        absent = finite & ~present
        state[present] = "partial_active"
        if np.any(present):
            first_p = int(np.flatnonzero(present)[0])
            last_p = int(np.flatnonzero(present)[-1])
            idx = np.arange(n)
            state[absent & (idx < first_p)] = "pre_vibrato"
            state[absent & (idx > last_p)] = "post_vibrato"
            state[absent & (idx > first_p) & (idx < last_p)] = "interrupted"
        else:
            state[absent] = "no_vibrato"

        if np.any(stable_mask):
            first_s = int(np.flatnonzero(stable_mask)[0])
            last_s = int(np.flatnonzero(stable_mask)[-1])
            between = np.zeros(n, dtype=bool)
            between[first_s:last_s + 1] = True
            state[present & ~stable_mask & between] = "fragmented"
            if onset_idx is not None and onset_idx < first_s:
                build = np.zeros(n, dtype=bool)
                build[int(onset_idx):first_s] = True
                state[build & present] = "onset_build"
        state[stable_mask & finite] = "steady"

        if release_idx is not None:
            stop = int(release_end_idx) if release_end_idx is not None else n
            rel = np.zeros(n, dtype=bool)
            rel[int(release_idx):stop] = True
            state[rel & finite] = "release"

    phases: List[DynamicPhase] = []
    min_phase_samples = max(1, int(round(float(min_phase_duration_s) * fs)))
    i = 0
    while i < n:
        label = state[i]
        j = i
        while j + 1 < n and state[j + 1] == label:
            j += 1
        if (j - i + 1) >= min_phase_samples:
            phases.append(
                DynamicPhase(
                    name=str(label),
                    start_idx=i,
                    end_idx=j,
                    start_time_s=float(times_uniform[i]),
                    end_time_s=float(times_uniform[j]),
                    duration_s=float(times_uniform[j] - times_uniform[i]),
                    color=_PHASE_COLORS.get(str(label), "#457b9d"),
                )
            )
        i = j + 1
    return phases


def _compute_drift_rate(
    times_uniform: np.ndarray,
    reference_pitch_hz: np.ndarray,
    pitch_hz: Optional[np.ndarray] = None,
    period_samples: int = 0,
) -> float:
    """
    Slow pitch-drift rate in cents / second (VibratoScope 2.2.0).

    The slope is fitted to the de-vibratoed midline: the pitch in cents
    averaged twice over one vibrato period, which removes the vibrato
    whatever its phase at the ROI ends.  Only samples whose two averaging
    windows lie entirely inside a voiced segment are used.  NaN when less
    than two vibrato periods of midline remain.

    Without ``pitch_hz`` the slope is fitted to the slow reference line with
    0.36 s (two cycles at 5.5 Hz) left out at each end.
    """
    t = _as_float_array(times_uniform)
    if pitch_hz is None:
        ref = _as_float_array(reference_pitch_hz)
        valid = np.isfinite(t) & np.isfinite(ref) & (ref > 0)
        idx = np.flatnonzero(valid)
        if idx.size < 3:
            return np.nan
        dt = float(np.median(np.diff(t[idx]))) if idx.size > 1 else np.nan
        guard = int(round(0.36 / dt)) if np.isfinite(dt) and dt > 0 else 0
        idx = idx[guard:idx.size - guard] if idx.size > 2 * guard + 3 else np.array([], dtype=int)
        if idx.size < 3 or t[idx[-1]] <= t[idx[0]]:
            return np.nan
        cents = 1200.0 * np.log2(ref[idx] / np.median(ref[idx]))
        return float(np.polyfit(t[idx], cents, 1)[0])

    f0 = _as_float_array(pitch_hz)
    n = min(t.size, f0.size)
    t, f0 = t[:n], f0[:n]
    valid = np.isfinite(t) & np.isfinite(f0) & (f0 > 0)
    if np.sum(valid) < 3:
        return np.nan
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return np.nan
    window = _odd_window(int(period_samples)) if int(period_samples) >= 3 else _odd_window(int(round(0.2 / dt)))
    kernel = np.convolve(np.ones(window), np.ones(window)) / float(window * window)
    cents = np.full(n, np.nan)
    cents[valid] = 1200.0 * np.log2(f0[valid] / np.median(f0[valid]))
    tt, mm = [], []
    for s, e in _contiguous_true_runs(valid):
        if (e - s + 1) < kernel.size:
            continue
        mid = np.convolve(cents[s:e + 1], kernel, mode="valid")
        tt.append(t[s + window - 1:e + 1 - (window - 1)])
        mm.append(mid)
    if not tt:
        return np.nan
    tt = np.concatenate(tt)
    mm = np.concatenate(mm)
    if tt.size < 2 * window or tt[-1] <= tt[0]:
        return np.nan
    return float(np.polyfit(tt, mm, 1)[0])


def _compute_initial_phase_and_polarity(
    times_uniform: np.ndarray,
    vibrato_component: np.ndarray,
    phase_unwrapped_rad: np.ndarray,
    dynamic_rfc_cents_per_s: np.ndarray,
    modulation_energy: np.ndarray,
    onset_idx: Optional[int],
    fs: float,
    window_s: float = 0.08,
    active_energy_threshold: float = 0.20,
    core_extent_cents: float = np.nan,
    core_rate_hz: float = np.nan,
    min_movement_fraction: float = 0.10,
    min_movement_cents: float = 3.0,
    movement_signal: Optional[np.ndarray] = None,
) -> Dict[str, float | str]:
    """
    First movement of the vibrato (VibratoScope 2.2.0).

    The first movement is the first extremum of the movement signal, in
    the two periods before and 1.5 periods after the validated emergence
    time, whose size reaches max(min_movement_cents, min_movement_fraction
    x core half-extent).  A slower fade-in whose first excursions stay
    below that size is read at the first excursion that reaches it.

    ``movement_signal``: contour in cents on which the first movement is
    searched.  The analysis passes the lightly smoothed pitch; it is
    referred here to its median over the stretch before the vibrato, which
    has neither the pre-ringing of the band-pass filter nor the bend of the
    slow reference line before an abrupt start.  Default: the vibrato
    component.  Polarity is "upward" when that extremum is a peak
    and "downward" when it is a trough.  The initial phase is the analytic
    phase (0 = upper peak, -90 degrees = upward zero crossing) at the zero
    crossing that precedes this extremum.

    Without a validated onset the vibrato started outside the ROI: the
    result is "not_available" (2.1.x read the first active sample instead).
    """
    not_available = {
        "initial_phase_rad": np.nan,
        "initial_phase_degrees": np.nan,
        "initial_polarity": "not_available",
    }
    t = _as_float_array(times_uniform)
    x = _as_float_array(vibrato_component if movement_signal is None else movement_signal).copy()
    phase = _as_float_array(phase_unwrapped_rad)
    n = min(t.size, x.size, phase.size)
    if n < 5 or onset_idx is None or not (0 <= int(onset_idx) < n):
        return not_available

    period = float(fs) / float(core_rate_hz) if np.isfinite(core_rate_hz) and core_rate_hz > 0 else float(fs) / 5.5
    if not np.isfinite(core_extent_cents):
        finite_x = np.abs(x[:n][np.isfinite(x[:n])])
        core_extent_cents = float(np.percentile(finite_x, 90)) if finite_x.size else np.nan
    if not np.isfinite(core_extent_cents):
        return not_available
    threshold = max(float(min_movement_cents), float(min_movement_fraction) * float(core_extent_cents))

    i0 = max(0, int(onset_idx) - int(round(2.0 * period)))
    i1 = min(n, int(onset_idx) + int(round(1.5 * period)) + 1)
    if movement_signal is not None:
        b0 = max(0, i0 - int(round(0.25 * fs)))
        b1 = max(b0 + 1, int(onset_idx) - int(round(period)))
        pre = x[b0:b1]
        pre = pre[np.isfinite(pre)]
        if pre.size >= 5:
            x = x - float(np.median(pre))
    seg = x[i0:i1]
    if seg.size < 3 or not np.all(np.isfinite(seg)):
        good = np.isfinite(seg)
        if np.sum(good) < 3:
            return not_available
        # Keep the last gap-free stretch that contains the emergence time.
        start = int(onset_idx) - i0
        while start > 0 and good[start - 1]:
            start -= 1
        stop = int(onset_idx) - i0
        while stop < seg.size and good[stop]:
            stop += 1
        i0, seg = i0 + start, seg[start:stop]
        if seg.size < 3:
            return not_available

    d = np.diff(seg)
    first = None
    for k in range(1, seg.size - 1):
        if d[k - 1] * d[k] <= 0 and (d[k - 1] != 0 or d[k] != 0) and abs(seg[k]) >= threshold:
            if (seg[k] > 0 and d[k - 1] >= 0) or (seg[k] < 0 and d[k - 1] <= 0):
                first = k
                break
    if first is None:
        return {"initial_phase_rad": np.nan, "initial_phase_degrees": np.nan, "initial_polarity": "uncertain"}

    polarity = "upward" if seg[first] > 0 else "downward"
    initial_phase = np.nan
    for j in range(first, 0, -1):
        if seg[j - 1] == 0 or seg[j - 1] * seg[j] < 0:
            frac = 0.0 if seg[j - 1] == 0 else float(seg[j - 1] / (seg[j - 1] - seg[j]))
            a, b = phase[i0 + j - 1], phase[i0 + j]
            if np.isfinite(a) and np.isfinite(b):
                initial_phase = float(_wrap_to_pi(a + frac * (b - a)))
            break
    return {
        "initial_phase_rad": initial_phase,
        "initial_phase_degrees": float(np.degrees(initial_phase)) if np.isfinite(initial_phase) else np.nan,
        "initial_polarity": polarity,
    }


def _parabolic_peak_value(y: np.ndarray, k: int) -> float:
    """Value of the parabola through y[k-1], y[k], y[k+1] at its vertex."""
    if k <= 0 or k >= len(y) - 1:
        return float(y[k])
    a, b, c = float(y[k - 1]), float(y[k]), float(y[k + 1])
    den = a - 2.0 * b + c
    if not np.isfinite(den) or den == 0:
        return b
    return float(b - 0.125 * (a - c) ** 2 / den)


def _per_half_cycle_peak_rfc_cv(rfc: np.ndarray, mask: np.ndarray, period_samples: int) -> float:
    """CV (%) of the peak |RFC| of each half-cycle inside ``mask``.

    Each half-cycle of a vibrato has one maximum of |d cents / dt|.  Rising
    and falling half-cycles are each divided by their own mean peak, so a
    periodic but asymmetric waveform (fast rise, slow fall) gives 0; the CV
    of the pooled values grows with cycle-to-cycle variation of extent,
    rate or shape.  NaN with fewer than two half-cycles of each direction.
    """
    signed = _as_float_array(rfc)
    y = np.abs(signed)
    mask = np.asarray(mask, dtype=bool)
    if y.size < 5 or period_samples < 3:
        return np.nan
    ok = np.isfinite(y) & mask
    filled = np.where(ok, y, 0.0)
    peaks, _ = find_peaks(filled, distance=max(1, int(round(0.3 * period_samples))))
    peaks = [p for p in peaks if 0 < p < y.size - 1 and ok[p - 1] and ok[p] and ok[p + 1]]
    if len(peaks) < 4:
        return np.nan
    values = np.array([_parabolic_peak_value(y, p) for p in peaks], dtype=float)
    rising = np.array([signed[p] > 0 for p in peaks], dtype=bool)
    normalised = []
    for direction in (True, False):
        v = values[rising == direction]
        if v.size:
            v = v[v >= 0.3 * np.median(v)]
        if v.size < 2 or np.mean(v) <= 0:
            return np.nan
        normalised.append(v / np.mean(v))
    return _cv_percent(np.concatenate(normalised))


def _half_peak_to_peak_extent(
    residual_cents: np.ndarray,
    vibrato_component: np.ndarray,
    mask: np.ndarray,
    period_samples: int,
    smoothing_window: int,
    smoothing_polyorder: int,
    smoothing_gain: float = 1.0,
    min_prominence_cents: float = 3.0,
) -> float:
    """Mean half peak-to-peak extent (cents) of the cycles inside ``mask``.

    Extrema are located on the vibrato component and read on the
    drift-removed residual after the light Savitzky-Golay smoothing only
    (no 15 Hz band limit), with parabolic interpolation.  Each pair of
    neighbouring peak and trough gives one half-extent |v2 - v1| / 2.  For a
    sinusoid this equals the analytic-envelope half-extent; for a
    non-sinusoidal waveform it keeps the harmonics the envelope leaves out.
    """
    comp = _as_float_array(vibrato_component)
    resid = _as_float_array(residual_cents)
    mask = np.asarray(mask, dtype=bool)
    n = min(comp.size, resid.size, mask.size)
    if n < 5 or period_samples < 3 or not np.any(mask[:n]):
        return np.nan
    comp, resid, mask = comp[:n], resid[:n], mask[:n]
    smooth = _safe_savgol(resid, smoothing_window, smoothing_polyorder)
    fill = _nan_interp_1d(comp)
    if not np.all(np.isfinite(fill)):
        return np.nan
    distance = max(1, int(round(0.35 * period_samples)))
    peaks, _ = find_peaks(fill, prominence=float(min_prominence_cents), distance=distance)
    troughs, _ = find_peaks(-fill, prominence=float(min_prominence_cents), distance=distance)
    quarter = max(1, int(round(0.25 * period_samples)))
    extrema = []
    for kind, indices in ((1, peaks), (-1, troughs)):
        for p in indices:
            lo, hi = max(1, p - quarter), min(n - 1, p + quarter + 1)
            window = kind * smooth[lo:hi]
            if hi - lo < 1 or not np.all(np.isfinite(window)) or not np.all(mask[lo:hi]):
                continue
            k = lo + int(np.argmax(window))
            value = kind * _parabolic_peak_value(kind * smooth, k) if np.isfinite(smooth[k - 1]) and k + 1 < n and np.isfinite(smooth[k + 1]) else smooth[k]
            extrema.append((k, kind, float(value)))
    extrema.sort()
    halves = [abs(b[2] - a[2]) / 2.0 for a, b in zip(extrema[:-1], extrema[1:])
              if a[1] != b[1] and (b[0] - a[0]) <= period_samples]
    if len(halves) < 2:
        return np.nan
    gain = smoothing_gain if np.isfinite(smoothing_gain) and smoothing_gain > 0 else 1.0
    return float(np.mean(halves) / gain)


def _detect_release(
    extent: np.ndarray,
    stable_mask: np.ndarray,
    core_extent: float,
    extent_tolerance: float,
    release_ratio: float,
    presence_threshold: float,
    min_run_samples: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Release start and extinction indices (VibratoScope 2.2.0).

    A release is a fall of the half-extent after the last stable sample:
    - it is present when the half-extent stays at or below
      release_ratio x core half-extent for at least ``min_run_samples``,
      with no unvoiced gap between the last stable sample and that point;
    - it starts at the last downward crossing of the lower edge of the
      stable band (core - tolerance) before that point;
    - it ends (extinction) at the first later sample from which the
      half-extent stays below the presence threshold for ``min_run_samples``.

    Returns (start index or None, extinction index or None).  A vibrato that
    leaves the stable band upwards (crescendo) or only in rate has no release.
    """
    extent = _as_float_array(extent)
    stable_mask = np.asarray(stable_mask, dtype=bool)
    n = extent.size
    if n == 0 or not np.any(stable_mask) or not np.isfinite(core_extent):
        return None, None
    last_stable = int(np.flatnonzero(stable_mask)[-1])
    after = np.arange(n) > last_stable
    low = after & np.isfinite(extent) & (extent <= float(release_ratio) * float(core_extent))
    low_run = _first_persistent_run(low, max(1, int(min_run_samples)))
    if low_run is None:
        return None, None
    if not np.all(np.isfinite(extent[last_stable + 1:low_run[0] + 1])):
        return None, None
    lower_edge = float(core_extent) - float(extent_tolerance)
    above = np.flatnonzero(extent[last_stable + 1:low_run[0] + 1] >= lower_edge)
    start = last_stable + 1 + (int(above[-1]) + 1 if above.size else 0)
    start = min(start, int(low_run[0]))
    gone = (np.arange(n) >= start) & np.isfinite(extent) & (extent < float(presence_threshold))
    gone_run = _first_persistent_run(gone, max(1, int(min_run_samples)))
    end = int(gone_run[0]) if gone_run is not None and np.all(np.isfinite(extent[start:gone_run[0] + 1])) else None
    return int(start), end



def _mean_rise_fall_rfc(rfc: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Mean RFC of the rising and of the falling parts inside ``mask``.

    Each mean is the sum of the RFC samples of one sign divided by the time
    (in samples) spent with that sign, the sign changes being located by
    linear interpolation between samples.
    """
    y = _as_float_array(rfc)
    mask = np.asarray(mask, dtype=bool)
    ok = np.isfinite(y) & mask[:y.size] if mask.size >= y.size else np.zeros(y.size, dtype=bool)
    pos_sum = neg_sum = pos_time = neg_time = 0.0
    for s, e in _contiguous_true_runs(ok):
        seg = y[s:e + 1]
        if seg.size < 2:
            continue
        pos_sum += float(np.sum(seg[seg > 0]))
        neg_sum += float(-np.sum(seg[seg < 0]))
        a, b = seg[:-1], seg[1:]
        # Each sample owns half of each neighbouring interval.
        same = (a * b) >= 0
        pos_time += float(np.sum(same & ((a + b) > 0)))
        neg_time += float(np.sum(same & ((a + b) < 0)))
        cross = ~same
        frac = np.where(cross, a / np.where(cross, a - b, 1.0), 0.0)
        pos_time += float(np.sum(np.where(cross & (a > 0), frac, 0.0)) + np.sum(np.where(cross & (a < 0), 1.0 - frac, 0.0)))
        neg_time += float(np.sum(np.where(cross & (a < 0), frac, 0.0)) + np.sum(np.where(cross & (a > 0), 1.0 - frac, 0.0)))
    rise = pos_sum / pos_time if pos_time > 0 else np.nan
    fall = neg_sum / neg_time if neg_time > 0 else np.nan
    return float(rise), float(fall)


def analyze_vibrato_dynamics(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    audio_signal: Optional[np.ndarray] = None,
    sr: Optional[float] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> VibratoDynamicsResult:
    """
    End-to-end dynamic vibrato analysis.

    VibratoScope 2.2.0 definitions are used by default.  Passing
    ``dynamics_2_2_corrections=False`` (as DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS
    does) reproduces the 2.1.x results.

    Times in the result are on the time base of ``times``.  All extents are
    half-extents in cents.  A quantity that cannot be measured is NaN (or
    "not_available"), never 0, 50 or 100.
    """
    opts = dict(VIBRATO_DYNAMICS_DEFAULTS)
    if options:
        opts.update(options)
    if not bool(opts.get("dynamics_2_2_corrections", True)):
        return _analyze_vibrato_dynamics_legacy(times, pitch_hz, audio_signal=audio_signal, sr=sr, options=options)

    fs = float(opts["resample_fs"])
    dyn = extract_vibrato_dynamics(times=times, pitch_hz=pitch_hz, audio_signal=audio_signal, sr=sr, options=opts)

    t = dyn["times_uniform"]
    n = len(t)
    extent = dyn["dynamic_extent_cents"]
    rate = dyn["dynamic_rate_hz"]
    rfc = dyn["dynamic_rfc_cents_per_s"]
    abs_rfc = dyn["dynamic_abs_rfc_cents_per_s"]
    energy = dyn["modulation_energy"]
    vibrato_detected = bool(dyn["vibrato_detected"])
    presence_threshold = float(dyn["presence_threshold_cents"])
    period_samples = int(dyn["period_samples"])
    core_rate = float(dyn["core_rate_hz"])

    nan_info = {"core_extent": np.nan, "core_rate": np.nan, "extent_tol": np.nan, "rate_tol": np.nan}
    if vibrato_detected:
        stable_mask, stable_info = _build_stable_mask(
            extent=extent, rate=rate, energy=energy, fs=fs,
            stable_extent_tol_ratio=float(opts["stable_extent_tolerance_ratio"]),
            stable_rate_tol_ratio=float(opts["stable_rate_tolerance_ratio"]),
            min_stable_duration_s=float(opts["min_stable_duration_s"]),
            merge_short_gaps_s=float(opts["merge_short_gaps_s"]),
        )
    else:
        stable_mask, stable_info = np.zeros(n, dtype=bool), dict(nan_info)
    stability_score = _compute_stability_score(extent, rate, stable_info)

    core_extent = float(stable_info.get("core_extent", np.nan))
    if not np.isfinite(core_extent) and vibrato_detected:
        core_extent = float(dyn["core_extent_cents"])
    extent_tol = float(stable_info.get("extent_tol", np.nan))
    if not np.isfinite(extent_tol) and np.isfinite(core_extent):
        extent_tol = max(3.0, core_extent * float(opts["stable_extent_tolerance_ratio"]))

    min_emergence_samples = max(1, int(round(float(opts["min_emergence_duration_s"]) * fs)))
    if np.isfinite(core_rate) and core_rate > 0:
        edge_guard_s = max(float(opts["edge_guard_min_s"]), float(opts["edge_guard_cycles"]) / core_rate)
    else:
        edge_guard_s = max(float(opts["edge_guard_min_s"]), float(opts["excerpt_context_s"]))
    edge_guard_samples = max(1, int(round(edge_guard_s * fs)))
    context_samples = max(edge_guard_samples, int(round(float(opts["excerpt_context_s"]) * fs)))
    min_break_samples = int(round(float(opts["merge_short_gaps_s"]) * fs))

    # ------------------------------------------------------------------
    # Onset
    # ------------------------------------------------------------------
    emergence_mask = np.zeros(n, dtype=bool)
    if vibrato_detected:
        emergence_mask = np.isfinite(extent) & (extent >= presence_threshold)
    emergence_run = _first_persistent_run(emergence_mask, min_emergence_samples)
    steady_run = _find_longest_run(stable_mask)

    onset_candidate_time_s = np.nan
    onset_present = False
    emergence_time_s = np.nan
    onset_stabilization_time_s = np.nan
    onset_idx: Optional[int] = None
    boundary_notes: List[str] = []

    if emergence_run is not None:
        onset_idx_candidate = int(emergence_run[0])
        onset_candidate_time_s = float(t[onset_idx_candidate])
        onset_valid, onset_reason = _validate_onset_candidate(
            onset_idx=onset_idx_candidate, times_uniform=t, extent=extent, energy=energy,
            stability_score=stability_score, core_extent=core_extent,
            emergence_threshold=presence_threshold,
            edge_guard_samples=edge_guard_samples, context_samples=context_samples,
        )
        if steady_run is not None and onset_idx_candidate >= steady_run[0]:
            onset_valid = False
            if not onset_reason:
                onset_reason = "Detected onset occurs inside or after the stable region."
        if onset_valid:
            onset_present = True
            onset_idx = onset_idx_candidate
            emergence_time_s = float(t[onset_idx_candidate])
            if steady_run is not None and onset_idx_candidate < steady_run[0]:
                onset_stabilization_time_s = float(t[steady_run[0]] - t[onset_idx_candidate])
        elif onset_reason:
            boundary_notes.append(onset_reason)

    steady_start_s = float(t[steady_run[0]]) if steady_run is not None else np.nan
    steady_end_s = float(t[steady_run[1]]) if steady_run is not None else np.nan

    # ------------------------------------------------------------------
    # Release: a fall of the half-extent after the last stable sample.
    # ------------------------------------------------------------------
    release_idx, release_end_idx = (None, None)
    if steady_run is not None:
        release_idx, release_end_idx = _detect_release(
            extent=extent, stable_mask=stable_mask, core_extent=core_extent,
            extent_tolerance=extent_tol,
            release_ratio=float(opts["release_energy_ratio"]),
            presence_threshold=presence_threshold,
            min_run_samples=max(1, int(round(0.08 * fs))),
        )
    offset_present = release_idx is not None
    release_candidate_time_s = float(t[release_idx]) if offset_present else np.nan
    release_start_s = float(t[release_idx]) if offset_present else np.nan
    release_end_s = float(t[release_end_idx]) if release_end_idx is not None else np.nan
    release_destabilization_time_s = np.nan
    if release_end_idx is not None:
        last_stable = int(np.flatnonzero(stable_mask)[-1])
        release_destabilization_time_s = float(t[release_end_idx] - t[last_stable])
    elif offset_present:
        boundary_notes.append("The release is not completed inside the ROI.")

    boundary_caution = " ".join(dict.fromkeys(boundary_notes))

    if vibrato_detected:
        excerpt_kind = _classify_excerpt_kind(
            onset_present=onset_present, offset_present=offset_present, steady_run=steady_run,
            raw_onset_detected=emergence_run is not None, raw_release_detected=offset_present,
        )
    else:
        excerpt_kind = "no_vibrato_detected"

    phases = _build_phase_sequence(
        times_uniform=t, energy=energy, stable_mask=stable_mask,
        onset_idx=onset_idx if onset_present else None, steady_run=steady_run,
        release_idx=release_idx, fs=fs,
        min_phase_duration_s=float(opts["min_phase_duration_s"]),
        extent=extent, presence_threshold=presence_threshold, release_end_idx=release_end_idx,
    )

    # ------------------------------------------------------------------
    # Stable-region statistics (longest stable run).  The tracks are already
    # NaN at the trimmed segment edges, so no further edge guard is applied.
    # ------------------------------------------------------------------
    stats_mask = np.zeros(n, dtype=bool)
    if steady_run is not None:
        stats_mask[steady_run[0]:steady_run[1] + 1] = True
    stable_extent = extent[stats_mask]
    stable_rate = rate[stats_mask]
    stable_rfc = rfc[stats_mask]
    stable_abs_rfc = abs_rfc[stats_mask]

    def _mean(x):
        return float(np.nanmean(x)) if np.any(np.isfinite(x)) else np.nan

    def _sd(x):
        return float(np.nanstd(x, ddof=1)) if np.sum(np.isfinite(x)) >= 2 else np.nan

    stable_mean_rate = _mean(stable_rate)
    stable_mean_extent = _mean(stable_extent)
    stable_cv_rate = _cv_percent(stable_rate)
    stable_cv_extent = _cv_percent(stable_extent)
    stable_rate_sd = _sd(stable_rate)
    stable_extent_sd = _sd(stable_extent)
    stable_mean_abs_rfc = _mean(stable_abs_rfc)
    stable_peak_abs_rfc = float(np.nanmax(stable_abs_rfc)) if np.any(np.isfinite(stable_abs_rfc)) else np.nan
    # 2.2.0: CV of the peak |RFC| of each half-cycle (2.1.x: CV of all |RFC|
    # samples, which is 48.3 % for any sinusoid).
    stable_cv_rfc = _per_half_cycle_peak_rfc_cv(rfc, stats_mask, period_samples)

    # 2.2.0: mean rising and falling RFC over the rising and falling time
    # measured between interpolated zero crossings (2.1.x divided by the
    # number of positive / negative samples, which differs between rise and
    # fall whenever the vibrato period is commensurate with the grid).
    stable_rise_mean_rfc, stable_fall_mean_rfc = _mean_rise_fall_rfc(rfc, stats_mask)
    if np.isfinite(stable_rise_mean_rfc) and np.isfinite(stable_fall_mean_rfc) and max(stable_rise_mean_rfc, stable_fall_mean_rfc) > 0:
        stable_rfc_symmetry = float(100.0 * min(stable_rise_mean_rfc, stable_fall_mean_rfc) / max(stable_rise_mean_rfc, stable_fall_mean_rfc))
    else:
        stable_rfc_symmetry = np.nan

    post_bp_window = _window_samples_from_ms(float(opts["post_bandpass_savgol_ms"]), fs=fs, minimum=5)
    post_poly = int(opts["post_bandpass_savgol_polyorder"])
    smoothing_gain = 1.0
    if np.isfinite(core_rate) and post_bp_window > post_poly:
        smoothing_gain = float(_fir_gain_at_frequencies(
            savgol_coeffs(post_bp_window, post_poly, use="conv"), np.array([core_rate]), fs)[0])
        if dyn.get("input_hop_s") is not None and bool(opts.get("compensate_input_hop", True)) \
                and str(opts["resample_method"]).strip().lower() == "linear":
            smoothing_gain *= _linear_interpolation_gain(core_rate, float(dyn["input_hop_s"]), fs)
    p2p_window = _window_samples_from_ms(float(opts.get("half_p2p_smoothing_ms", 41.0)), fs=fs, minimum=3)
    p2p_gain = 1.0
    if np.isfinite(core_rate) and p2p_window > post_poly:
        p2p_gain = float(_fir_gain_at_frequencies(
            savgol_coeffs(p2p_window, post_poly, use="conv"), np.array([core_rate]), fs)[0])
        p2p_gain *= smoothing_gain / max(float(_fir_gain_at_frequencies(
            savgol_coeffs(post_bp_window, post_poly, use="conv"), np.array([core_rate]), fs)[0]), 1e-9) \
            if post_bp_window > post_poly else 1.0
    stable_half_p2p_extent = _half_peak_to_peak_extent(
        dyn["residual_cents"], dyn["vibrato_component_cents"], stats_mask, period_samples,
        p2p_window, post_poly, smoothing_gain=p2p_gain,
        min_prominence_cents=float(opts["excursion_prominence_cents"]),
    )

    # ------------------------------------------------------------------
    # Continuity of the vibrato over the excerpt
    # ------------------------------------------------------------------
    present, present_runs = _vibrato_present_runs(extent, presence_threshold, min_break_samples)
    n_analyzed = int(np.sum(np.isfinite(extent)))
    if vibrato_detected and n_analyzed > 0:
        vibrato_present_share = float(np.sum(present) / n_analyzed)
        straight_tone_share = float(1.0 - vibrato_present_share)
        interruption_count = int(max(0, len(present_runs) - 1))
    elif n_analyzed > 0:
        vibrato_present_share, straight_tone_share, interruption_count = 0.0, 1.0, 0
    else:
        vibrato_present_share, straight_tone_share, interruption_count = np.nan, np.nan, 0

    fragmentation_index = _compute_fragmentation_index(
        phases, stable_mask, extent=extent, presence_threshold=presence_threshold,
        min_break_samples=min_break_samples,
    )
    stability_index = _compute_stability_index(stable_cv_rate, stable_cv_extent, fragmentation_index)
    drift_rate = _compute_drift_rate(t, dyn["reference_pitch_hz"], pitch_hz=dyn["pitch_uniform_hz"],
                                     period_samples=period_samples)

    def _range_95_5(x):
        x = x[np.isfinite(x)]
        return float(np.percentile(x, 95) - np.percentile(x, 5)) if x.size >= 5 else np.nan

    # Ranges over the samples where vibrato is present (edges already trimmed).
    dynamic_range_extent = _range_95_5(extent[present]) if vibrato_detected else np.nan
    dynamic_range_rate = _range_95_5(rate[present]) if vibrato_detected else np.nan

    # ------------------------------------------------------------------
    # Phase-sensitive extensions
    # ------------------------------------------------------------------
    if vibrato_detected:
        initial_phase_metrics = _compute_initial_phase_and_polarity(
            times_uniform=t,
            vibrato_component=dyn["vibrato_component_cents"],
            phase_unwrapped_rad=dyn["vibrato_phase_rad"],
            dynamic_rfc_cents_per_s=rfc,
            modulation_energy=energy,
            onset_idx=onset_idx if onset_present else None,
            fs=fs,
            window_s=float(opts["initial_polarity_window_s"]),
            active_energy_threshold=float(opts["phase_active_energy_threshold"]),
            core_extent_cents=core_extent,
            core_rate_hz=core_rate,
            min_movement_fraction=float(opts.get("first_movement_min_fraction", 0.10)),
            min_movement_cents=float(opts["excursion_prominence_cents"]),
            movement_signal=_safe_savgol(
                1200.0 * np.log2(np.where(np.asarray(dyn["pitch_uniform_hz"], dtype=float) > 0,
                                          dyn["pitch_uniform_hz"], np.nan)),
                post_bp_window, post_poly),
        )
    else:
        initial_phase_metrics = {"initial_phase_rad": np.nan, "initial_phase_degrees": np.nan,
                                 "initial_polarity": "not_available"}

    # Phase slips (2.2.0).  The statistic is the phase advance over a short
    # window (phase_slip_window_cycles of a period) compared with the advance
    # expected from the running-median rate over five periods, in cycles.
    # A slip of phi cycles inside the window changes it by phi;
    # cycle-to-cycle period jitter of relative size eps changes it by only
    # eps x window; a periodic non-sinusoidal waveform makes it oscillate
    # within every cycle.  A slip is an event that stands out from both:
    # the excess must reach phase_slip_min_cycles and
    # phase_slip_ripple_factor times the 90th percentile of the absolute
    # excess of the whole excerpt, and it must be brief (localisation).
    nan_slips = {"phase_continuity_index": np.nan, "phase_slip_continuity_index": np.nan,
                 "phase_slip_count": 0, "phase_slip_rate_per_s": np.nan, "phase_slip_fraction": np.nan}
    phase_continuity_metrics = dict(nan_slips)
    if vibrato_detected and period_samples >= 3:
        raw_rate = dyn["instantaneous_rate_raw_hz"]
        window_cycles = float(np.clip(float(opts.get("phase_slip_window_cycles", 0.5)), 0.1, 1.0))
        short_window = _odd_window(max(3, int(round(window_cycles * period_samples))))
        short_rate = _nan_moving_average(raw_rate, short_window)
        period_rate = _nan_moving_average(raw_rate, _odd_window(period_samples))
        slip_reference_rate = _rolling_nanmedian(period_rate, _odd_window(5 * period_samples))
        trusted = np.isfinite(rate) & np.isfinite(short_rate) & np.isfinite(slip_reference_rate) \
            & (slip_reference_rate > 0)
        # The phase of a weak vibrato (fade-in, fade-out, edge of an
        # interruption) is not reliable enough to call a slip.
        if np.isfinite(core_extent):
            trusted &= np.isfinite(extent) & (extent >= 0.5 * core_extent)
        # Phase excess in cycles within the short window.
        excess = np.full(n, np.nan, dtype=float)
        excess[trusted] = (short_rate[trusted] - slip_reference_rate[trusted]) * (short_window / fs)
        threshold_cycles = float(opts.get("phase_slip_min_cycles", 0.15))
        if np.sum(trusted) >= 5:
            ripple = float(np.percentile(np.abs(excess[trusted]), 90.0))
            threshold_cycles = max(threshold_cycles, float(opts.get("phase_slip_ripple_factor", 1.5)) * ripple)
        is_slip = trusted & (np.abs(excess) >= threshold_cycles)
        # Localisation: the short-window deviation must exceed the one-period
        # deviation at the same instant by phase_slip_localisation_ratio (a
        # slip gives about 1 / window_cycles, a cycle of different period 1).
        ratio = float(opts.get("phase_slip_localisation_ratio", 1.5))
        if ratio > 0:
            is_slip &= np.abs(short_rate - slip_reference_rate) >= ratio * np.abs(period_rate - slip_reference_rate)
        # Deviations that are not slips do not lower the slip-continuity index.
        slip_rate = np.where(is_slip, short_rate, slip_reference_rate)
        slip_rate[~trusted] = np.nan
        phase_continuity_metrics = _compute_phase_continuity_metrics(
            phase_unwrapped_rad=dyn["vibrato_phase_rad"],
            instantaneous_rate_raw_hz=slip_rate,
            dynamic_rate_hz=slip_reference_rate,
            modulation_energy=energy,
            times_uniform=t,
            fs=fs,
            active_energy_threshold=float(opts["phase_active_energy_threshold"]),
            slip_abs_hz=0.0,
            slip_relative_deviation=1e-9,
        )

    phase_slip_continuity = float(phase_continuity_metrics.get("phase_slip_continuity_index", np.nan))

    phase_dynamic_continuity, phase_dynamic_label = (np.nan, "not_available")
    if np.isfinite(phase_slip_continuity) and np.isfinite(stability_index):
        phase_dynamic_continuity, phase_dynamic_label = _compute_phase_dynamic_continuity(
            phase_slip_continuity_index=phase_slip_continuity,
            stability_index=stability_index,
            fragmentation_index=fragmentation_index,
            weight_phase_slip=float(opts["phase_dynamic_weight_phase_slip"]),
            weight_stability=float(opts["phase_dynamic_weight_stability"]),
            weight_fragmentation=float(opts["phase_dynamic_weight_fragmentation"]),
        )

    nan_excursion = {"upper_excursion_mean_cents": np.nan, "lower_excursion_mean_cents": np.nan,
                     "excursion_asymmetry_percent": np.nan, "excursion_balance_label": "not_available"}
    excursion_metrics = dict(nan_excursion)
    if vibrato_detected:
        excursion_metrics = _compute_excursion_asymmetry_metrics(
            vibrato_component=dyn["vibrato_component_cents"],
            stable_mask=stable_mask if np.any(stable_mask) else present,
            modulation_energy=energy,
            fs=fs,
            min_prominence_cents=float(opts["excursion_prominence_cents"]),
            balance_threshold_percent=float(opts["excursion_balance_threshold_percent"]),
            active_energy_threshold=float(opts["phase_active_energy_threshold"]),
        )

    amfm_phase_metrics = _amfm_phase_metrics_2_2(
        fm_phase_rad=dyn["vibrato_phase_rad"] if vibrato_detected else None,
        am_component=dyn["amplitude_component_db"],
        usable=present,
        n_pad=int(round(float(opts.get("edge_extension_s", 1.0)) * fs)),
        order=int(opts.get("edge_extension_ar_order", 24)),
        fs=fs,
    )

    finite_t = t[np.isfinite(t)]
    t_start = float(finite_t[0]) if finite_t.size else np.nan
    duration_s = float(t[-1] - t[0]) if n >= 2 else np.nan
    coupling_r = float(dyn["amplitude_coupling_r"]) if np.isfinite(dyn["amplitude_coupling_r"]) else np.nan
    coupling_lag = float(dyn["amplitude_coupling_lag_s"]) if np.isfinite(dyn["amplitude_coupling_lag_s"]) else np.nan
    coupling_label = str(dyn["amplitude_coupling_label"])
    if not vibrato_detected:
        # Without vibrato there is no FM component to relate the envelope to.
        coupling_r, coupling_lag, coupling_label = np.nan, np.nan, "not_available"

    dynamic_label, feedback_lines, technical_notes = _generate_teacher_feedback(
        excerpt_kind=excerpt_kind,
        onset_present=onset_present,
        offset_present=offset_present,
        # 2.2.0: time from the start of the excerpt, not the absolute time.
        emergence_time_s=emergence_time_s - t_start,
        stabilization_time_s=onset_stabilization_time_s,
        release_time_s=release_start_s - t_start,
        stable_mean_rate_hz=stable_mean_rate,
        stable_mean_extent_cents=stable_mean_extent,
        stable_cv_rate_percent=stable_cv_rate,
        stable_cv_extent_percent=stable_cv_extent,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        amplitude_coupling_label=coupling_label,
        amplitude_coupling_r=coupling_r,
        duration_s=duration_s,
        boundary_caution=boundary_caution,
        style=str(opts.get("feedback_style", "pedagogical")),
    )
    if not vibrato_detected:
        dynamic_label = "no_vibrato_detected"

    initial_polarity = str(initial_phase_metrics.get("initial_polarity", "not_available"))
    if initial_polarity != "not_available":
        technical_notes.append(f"Initial vibrato polarity: {initial_polarity}")
    if np.isfinite(phase_slip_continuity):
        technical_notes.append(f"Phase-slip continuity index: {phase_slip_continuity:.2f}/100")
    if np.isfinite(phase_dynamic_continuity):
        technical_notes.append(
            f"Phase-dynamic continuity index: {phase_dynamic_continuity:.2f}/100 "
            f"({phase_dynamic_label.replace('_', ' ')})"
        )
    excursion_label = str(excursion_metrics.get("excursion_balance_label", "not_available"))
    excursion_asym = float(excursion_metrics.get("excursion_asymmetry_percent", np.nan))
    if excursion_label != "not_available" and np.isfinite(excursion_asym):
        technical_notes.append(f"Upper/lower excursion balance: {excursion_label} ({excursion_asym:.2f}%)")
    if np.isfinite(coupling_r):
        technical_notes.append(
            f"FM-AM correlation: r = {coupling_r:.3f} ({coupling_label.replace('_', ' ')})"
        )
    amfm_plv = float(amfm_phase_metrics.get("amfm_phase_locking_value", np.nan))
    if np.isfinite(amfm_plv):
        technical_notes.append(
            f"AM/FM phase-locking value: {amfm_plv:.3f} "
            f"({str(amfm_phase_metrics.get('amfm_phase_stability_label', 'not_available')).replace('_', ' ')})"
        )

    return VibratoDynamicsResult(
        times_uniform=t,
        pitch_uniform_hz=dyn["pitch_uniform_hz"],
        reference_pitch_hz=dyn["reference_pitch_hz"],
        residual_cents=dyn["residual_cents"],
        vibrato_component_cents=dyn["vibrato_component_cents"],
        dynamic_extent_cents=extent,
        dynamic_rate_hz=rate,
        dynamic_rfc_cents_per_s=rfc,
        dynamic_abs_rfc_cents_per_s=abs_rfc,
        modulation_energy=energy,
        stability_score=stability_score,
        stable_mask=stable_mask,
        vibrato_phase_rad=dyn["vibrato_phase_rad"],
        vibrato_phase_wrapped_rad=dyn["vibrato_phase_wrapped_rad"],
        instantaneous_rate_raw_hz=dyn["instantaneous_rate_raw_hz"],
        initial_phase_rad=float(initial_phase_metrics.get("initial_phase_rad", np.nan)),
        initial_phase_degrees=float(initial_phase_metrics.get("initial_phase_degrees", np.nan)),
        initial_polarity=initial_polarity,
        phase_continuity_index=phase_slip_continuity,
        phase_slip_continuity_index=phase_slip_continuity,
        phase_slip_count=int(phase_continuity_metrics.get("phase_slip_count", 0)),
        phase_slip_rate_per_s=float(phase_continuity_metrics.get("phase_slip_rate_per_s", np.nan)),
        phase_slip_fraction=float(phase_continuity_metrics.get("phase_slip_fraction", np.nan)),
        phase_dynamic_continuity_index=phase_dynamic_continuity,
        phase_dynamic_continuity_label=phase_dynamic_label,
        upper_excursion_mean_cents=float(excursion_metrics.get("upper_excursion_mean_cents", np.nan)),
        lower_excursion_mean_cents=float(excursion_metrics.get("lower_excursion_mean_cents", np.nan)),
        excursion_asymmetry_percent=float(excursion_metrics.get("excursion_asymmetry_percent", np.nan)),
        excursion_balance_label=str(excursion_metrics.get("excursion_balance_label", "not_available")),
        amplitude_rms_db=dyn["amplitude_rms_db"],
        amplitude_component_db=dyn["amplitude_component_db"],
        amplitude_coupling_r=coupling_r,
        amplitude_coupling_lag_s=coupling_lag,
        amplitude_coupling_label=coupling_label,
        amfm_phase_lag_rad=float(amfm_phase_metrics.get("amfm_phase_lag_rad", np.nan)),
        amfm_phase_lag_degrees=float(amfm_phase_metrics.get("amfm_phase_lag_degrees", np.nan)),
        amfm_phase_locking_value=float(amfm_phase_metrics.get("amfm_phase_locking_value", np.nan)),
        amfm_phase_stability_label=str(amfm_phase_metrics.get("amfm_phase_stability_label", "not_available")),
        excerpt_kind=excerpt_kind,
        onset_present=onset_present,
        offset_present=offset_present,
        boundary_caution=boundary_caution,
        onset_candidate_time_s=onset_candidate_time_s,
        release_candidate_time_s=release_candidate_time_s,
        vibrato_emergence_time_s=emergence_time_s,
        onset_stabilization_time_s=onset_stabilization_time_s,
        steady_start_time_s=steady_start_s,
        steady_end_time_s=steady_end_s,
        release_start_time_s=release_start_s,
        release_end_time_s=release_end_s,
        release_destabilization_time_s=release_destabilization_time_s,
        stable_mean_rate_hz=stable_mean_rate,
        stable_mean_extent_cents=stable_mean_extent,
        stable_cv_rate_percent=stable_cv_rate,
        stable_cv_extent_percent=stable_cv_extent,
        stable_rate_sd_hz=stable_rate_sd,
        stable_extent_sd_cents=stable_extent_sd,
        drift_rate_cents_per_s=drift_rate,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        dynamic_range_extent_cents=dynamic_range_extent,
        dynamic_range_rate_hz=dynamic_range_rate,
        stable_mean_abs_rfc_cents_per_s=stable_mean_abs_rfc,
        stable_peak_abs_rfc_cents_per_s=stable_peak_abs_rfc,
        stable_cv_rfc_percent=stable_cv_rfc,
        stable_rise_mean_rfc_cents_per_s=stable_rise_mean_rfc,
        stable_fall_mean_rfc_cents_per_s=stable_fall_mean_rfc,
        stable_rfc_symmetry_percent=stable_rfc_symmetry,
        dynamic_label=dynamic_label,
        teacher_feedback_lines=feedback_lines,
        technical_notes=technical_notes,
        phases=phases,
        definitions_version="2.2.0",
        vibrato_detected=vibrato_detected,
        core_rate_hz=core_rate,
        core_extent_cents=core_extent if vibrato_detected else float(dyn["core_extent_cents"]),
        presence_threshold_cents=presence_threshold,
        stable_half_peak_to_peak_extent_cents=stable_half_p2p_extent,
        straight_tone_share=straight_tone_share,
        vibrato_present_share=vibrato_present_share,
        interruption_count=interruption_count,
        edge_trim_s=float(dyn["edge_trim_samples"]) / fs,
        input_hop_s=float(dyn["input_hop_s"]),
    )


# -----------------------------------------------------------------------------
# Flattening / export helpers
# -----------------------------------------------------------------------------


def dynamics_result_to_dict(result: VibratoDynamicsResult) -> Dict[str, float | str | bool]:
    """Flatten a dynamics result to a CSV-friendly dictionary."""
    stable_mask = np.asarray(result.stable_mask, dtype=bool)
    dynamic_rate = np.asarray(result.dynamic_rate_hz, dtype=float)
    dynamic_extent = np.asarray(result.dynamic_extent_cents, dtype=float)
    valid_dynamic = np.isfinite(dynamic_rate) & np.isfinite(dynamic_extent)
    n_valid_dynamic = int(np.sum(valid_dynamic))
    stable_core_ratio = (
        float(np.sum(stable_mask & valid_dynamic) / n_valid_dynamic)
        if n_valid_dynamic > 0 and stable_mask.size == valid_dynamic.size
        else np.nan
    )

    return {
        "Dynamics_ExcerptKind": result.excerpt_kind,
        "Dynamics_OnsetPresent": result.onset_present,
        "Dynamics_OffsetPresent": result.offset_present,
        "Dynamics_BoundaryCaution": result.boundary_caution,
        "Dynamics_OnsetCandidateTime_s": result.onset_candidate_time_s,
        "Dynamics_ReleaseCandidateTime_s": result.release_candidate_time_s,
        "Dynamics_VibratoEmergenceTime_s": result.vibrato_emergence_time_s,
        "Dynamics_OnsetStabilizationTime_s": result.onset_stabilization_time_s,
        "Dynamics_SteadyStart_s": result.steady_start_time_s,
        "Dynamics_SteadyEnd_s": result.steady_end_time_s,
        "Dynamics_ReleaseStart_s": result.release_start_time_s,
        "Dynamics_ReleaseEnd_s": result.release_end_time_s,
        "Dynamics_ReleaseDestabilizationTime_s": result.release_destabilization_time_s,
        "Dynamics_StableMeanRate_Hz": result.stable_mean_rate_hz,
        "Dynamics_StableMeanExtent_cents": result.stable_mean_extent_cents,
        "Dynamics_StableCVRate_%": result.stable_cv_rate_percent,
        "Dynamics_StableCVExtent_%": result.stable_cv_extent_percent,
        "Dynamics_StableRateSD_Hz": result.stable_rate_sd_hz,
        "Dynamics_StableExtentSD_cents": result.stable_extent_sd_cents,
        "Dynamics_DriftRate_cents_per_s": result.drift_rate_cents_per_s,
        "Dynamics_FragmentationIndex": result.fragmentation_index,
        "Dynamics_StabilityIndex": result.stability_index,
        "Dynamics_StableCoreRatio": stable_core_ratio,
        "Dynamics_DynamicRangeExtent_cents": result.dynamic_range_extent_cents,
        "Dynamics_DynamicRangeRate_Hz": result.dynamic_range_rate_hz,
        "Dynamics_StableMeanAbsRFC_cents_per_s": result.stable_mean_abs_rfc_cents_per_s,
        "Dynamics_StablePeakAbsRFC_cents_per_s": result.stable_peak_abs_rfc_cents_per_s,
        "Dynamics_StableCVRFC_%": result.stable_cv_rfc_percent,
        "Dynamics_StableRiseMeanRFC_cents_per_s": result.stable_rise_mean_rfc_cents_per_s,
        "Dynamics_StableFallMeanRFC_cents_per_s": result.stable_fall_mean_rfc_cents_per_s,
        "Dynamics_StableRFCSymmetry_%": result.stable_rfc_symmetry_percent,
        "Dynamics_InitialPhase_rad": result.initial_phase_rad,
        "Dynamics_InitialPhase_degrees": result.initial_phase_degrees,
        "Dynamics_InitialPolarity": result.initial_polarity,
        "Dynamics_PhaseContinuityIndex": result.phase_continuity_index,
        "Dynamics_PhaseSlipContinuityIndex": result.phase_slip_continuity_index,
        "Dynamics_PhaseSlipCount": result.phase_slip_count,
        "Dynamics_PhaseSlipRate_per_s": result.phase_slip_rate_per_s,
        "Dynamics_PhaseSlipFraction": result.phase_slip_fraction,
        "Dynamics_PhaseDynamicContinuityIndex": result.phase_dynamic_continuity_index,
        "Dynamics_PhaseDynamicContinuityLabel": result.phase_dynamic_continuity_label,
        "Dynamics_UpperExcursionMean_cents": result.upper_excursion_mean_cents,
        "Dynamics_LowerExcursionMean_cents": result.lower_excursion_mean_cents,
        "Dynamics_ExcursionAsymmetry_%": result.excursion_asymmetry_percent,
        "Dynamics_ExcursionBalanceLabel": result.excursion_balance_label,
        "Dynamics_AMFMPhaseLag_rad": result.amfm_phase_lag_rad,
        "Dynamics_AMFMPhaseLag_degrees": result.amfm_phase_lag_degrees,
        "Dynamics_AMFMPhaseLockingValue": result.amfm_phase_locking_value,
        "Dynamics_AMFMPhaseStabilityLabel": result.amfm_phase_stability_label,
        "Dynamics_Label": result.dynamic_label,

        # FM-AM linear correlation.
        # Kept under the old AmplitudeCoupling names for backward compatibility,
        # and duplicated under clearer FMAMCorrelation names.
        "Dynamics_AmplitudeCoupling_r": result.amplitude_coupling_r,
        "Dynamics_AmplitudeCouplingLag_s": result.amplitude_coupling_lag_s,
        "Dynamics_AmplitudeCouplingLabel": result.amplitude_coupling_label,
        "Dynamics_FMAMCorrelation_r": result.amplitude_coupling_r,
        "Dynamics_FMAMCorrelationLag_s": result.amplitude_coupling_lag_s,
        "Dynamics_FMAMCorrelationLabel": result.amplitude_coupling_label,
        "Dynamics_Feedback": " | ".join(result.teacher_feedback_lines),
        "Dynamics_TechnicalNotes": " | ".join(result.technical_notes),

        # VibratoScope 2.2.0 additions.
        "Dynamics_DefinitionsVersion": getattr(result, "definitions_version", "2.1"),
        "Dynamics_VibratoDetected": bool(getattr(result, "vibrato_detected", True)),
        "Dynamics_CoreRate_Hz": getattr(result, "core_rate_hz", np.nan),
        "Dynamics_CoreHalfExtent_cents": getattr(result, "core_extent_cents", np.nan),
        "Dynamics_PresenceThreshold_cents": getattr(result, "presence_threshold_cents", np.nan),
        # Dynamics_StableMeanExtent_cents is the analytic-envelope half-extent
        # (amplitude of the 2-15 Hz component); repeated under an explicit name.
        "Dynamics_StableEnvelopeHalfExtent_cents": result.stable_mean_extent_cents,
        "Dynamics_StableHalfPeakToPeakExtent_cents": getattr(result, "stable_half_peak_to_peak_extent_cents", np.nan),
        "Dynamics_StraightToneShare": getattr(result, "straight_tone_share", np.nan),
        "Dynamics_VibratoPresentShare": getattr(result, "vibrato_present_share", np.nan),
        "Dynamics_InterruptionCount": getattr(result, "interruption_count", 0),
        "Dynamics_EdgeTrim_s": getattr(result, "edge_trim_s", np.nan),
        "Dynamics_InputHop_s": getattr(result, "input_hop_s", np.nan),
    }


def phases_to_dataframe(result: VibratoDynamicsResult) -> pd.DataFrame:
    """Convert phase annotations to a DataFrame."""
    rows = []
    for i, phase in enumerate(result.phases, start=1):
        rows.append({
            "Phase_Number": i,
            "Phase_Name": phase.name,
            "Start_Time_s": phase.start_time_s,
            "End_Time_s": phase.end_time_s,
            "Duration_s": phase.duration_s,
            "Confidence": phase.confidence,
            "Notes": phase.notes,
        })
    return pd.DataFrame(rows)


def dynamics_series_to_dataframe(result: VibratoDynamicsResult) -> pd.DataFrame:
    """
    Export the full time-varying dynamics series, including RFC.

    This gives a sample-by-sample table so the user can inspect how
    vibrato rate, extent, and RFC evolve across the selected ROI.
    """
    t = np.asarray(result.times_uniform, dtype=float)
    n = len(t)

    if n == 0:
        return pd.DataFrame()

    phase_labels = np.full(n, "", dtype=object)
    phase_confidence = np.full(n, np.nan, dtype=float)

    for phase in result.phases:
        mask = (t >= float(phase.start_time_s)) & (t <= float(phase.end_time_s))
        phase_labels[mask] = phase.name
        phase_confidence[mask] = phase.confidence

    data = {
        "Time_s": t,
        "Pitch_Hz": np.asarray(result.pitch_uniform_hz, dtype=float),
        "Reference_Pitch_Hz": np.asarray(result.reference_pitch_hz, dtype=float),
        "Residual_Cents": np.asarray(result.residual_cents, dtype=float),
        "Vibrato_Component_Cents": np.asarray(result.vibrato_component_cents, dtype=float),
        "Dynamic_Extent_Cents": np.asarray(result.dynamic_extent_cents, dtype=float),
        "Dynamic_Rate_Hz": np.asarray(result.dynamic_rate_hz, dtype=float),
        "Dynamic_RFC_CentsPerS": np.asarray(result.dynamic_rfc_cents_per_s, dtype=float),
        "Dynamic_AbsRFC_CentsPerS": np.asarray(result.dynamic_abs_rfc_cents_per_s, dtype=float),
        "Modulation_Energy": np.asarray(result.modulation_energy, dtype=float),
        "Stability_Score": np.asarray(result.stability_score, dtype=float),
        "StableMask": np.asarray(result.stable_mask, dtype=bool),
        "Phase_Label": phase_labels,
        "Phase_Confidence": phase_confidence,
    }

    if result.vibrato_phase_rad is not None and len(result.vibrato_phase_rad) == n:
        data["Vibrato_Phase_Unwrapped_Rad"] = np.asarray(result.vibrato_phase_rad, dtype=float)

    if result.vibrato_phase_wrapped_rad is not None and len(result.vibrato_phase_wrapped_rad) == n:
        data["Vibrato_Phase_Wrapped_Rad"] = np.asarray(result.vibrato_phase_wrapped_rad, dtype=float)

    if result.instantaneous_rate_raw_hz is not None and len(result.instantaneous_rate_raw_hz) == n:
        data["Instantaneous_Rate_Raw_Hz"] = np.asarray(result.instantaneous_rate_raw_hz, dtype=float)
        data["PhaseSlipContinuityIndex_Global"] = np.full(n, result.phase_slip_continuity_index, dtype=float)
        data["PhaseDynamicContinuityIndex_Global"] = np.full(n, result.phase_dynamic_continuity_index, dtype=float)

    if result.amplitude_rms_db is not None and len(result.amplitude_rms_db) == n:
        data["Amplitude_RMS_dB"] = np.asarray(result.amplitude_rms_db, dtype=float)

    if result.amplitude_component_db is not None and len(result.amplitude_component_db) == n:
        data["Amplitude_Component_dB"] = np.asarray(result.amplitude_component_db, dtype=float)

    return pd.DataFrame(data)


# -----------------------------------------------------------------------------
# Plotting helpers
# -----------------------------------------------------------------------------


def _add_gradient_background(ax, color_top="#0a1728", color_bottom="#0d1b2f", alpha=1.0):
    """Set the panel background.

    2.2.0: the background used to be an image drawn with imshow, which added
    the corners (0, 0) and (1, 1) to the data limits of the axes; the pitch
    axis then started at 0 Hz and the time axis at 0 s whatever the data.  A
    plain face colour leaves the data limits alone.
    """
    ax.set_facecolor("#0b192c")
    ax.patch.set_alpha(alpha)


def _shade_phases(ax, result: VibratoDynamicsResult):
    """Shade phase regions across a timeline plot."""
    for phase in result.phases:
        ax.axvspan(phase.start_time_s, phase.end_time_s, color=phase.color, alpha=0.22, linewidth=0)


def _draw_event_line(ax, x: float, color: str, label: Optional[str] = None, linestyle: str = "--", y: float = 0.98):
    """Draw a labeled vertical marker when time is valid.

    ``y`` is the height of the label in axes fraction, so that markers that
    lie close together can be given different heights.
    """
    if np.isfinite(x):
        ax.axvline(x, color=color, linestyle=linestyle, linewidth=1.6, alpha=0.95)
        if label:
            ax.annotate(
                f"{label}",
                xy=(x, y),
                xycoords=("data", "axes fraction"),
                xytext=(3, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color=color,
                bbox=dict(facecolor="#07111f", edgecolor=color, linewidth=0.6, alpha=0.92, pad=1.6),
                clip_on=False,
            )


# -----------------------------------------------------------------------------
# Main plotting function
# -----------------------------------------------------------------------------


_PHASE_DISPLAY_NAMES: Dict[str, str] = {
    "pre_vibrato": "before vibrato",
    "onset_build": "onset build",
    "steady": "steady",
    "release": "release",
    "post_vibrato": "after vibrato",
    "fragmented": "unstable between steady runs",
    "partial_active": "vibrato, not steady",
    "interrupted": "interruption",
    "no_vibrato": "no vibrato",
    "not_analyzed": "not analysed (edge or unvoiced)",
}


def plot_vibrato_dynamics_panel(
    result: VibratoDynamicsResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Multi-panel figure summarising the dynamic vibrato analysis.

    Panels: (A) pitch in Hz with the slow reference line; (B) pitch in cents
    relative to that line, the vibrato component and the half-extent
    envelope; (C) half-extent in cents and rate in Hz on two separate axes;
    (D) relative half-extent, closeness to the stable core and the detected
    stable samples; (E) z-scored FM and AM components when audio is
    available, otherwise the phase timeline; (F) summary table.

    All extents are half-extents (zero-to-peak), in cents.
    """
    import textwrap
    from matplotlib.patches import Patch

    base_name = os.path.basename(filename) if filename else "Vibrato Dynamics"
    if len(base_name) > 70:
        base_name = base_name[:34] + "..." + base_name[-33:]

    palette = {
        "pitch": "#38bdf8",
        "reference": "#f97316",
        "residual": "#94a3b8",
        "vibrato_component": "#60a5fa",
        "extent": "#22d3ee",
        "rate": "#f59e0b",
        "energy": "#2dd4bf",
        "stability": "#a78bfa",
        "amplitude": "#f472b6",
        "steady": "#2dd4bf",
        "release": "#f472b6",
        "onset": "#fbbf24",
        "grid": "#35506d",
        "text": "#edf4ff",
        "muted": "#9fb5d6",
        "axis_bg": "#0b192c",
        "border": "#365f8a",
    }

    fig = plt.figure(figsize=(18.5, 11.4), facecolor="#07111f")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.0], hspace=0.30, wspace=0.22)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.905, bottom=0.065)

    # One title line, clear of the panel titles.
    fig.suptitle(
        f"VibratoScope - Dynamic vibrato analysis - {base_name}",
        fontsize=16, fontweight="bold", color=palette["text"], y=0.975,
    )
    fig.text(
        0.5, 0.940,
        "Shaded time spans: green = steady, amber = onset build, pink = release.  "
        "All extents are half-extents (zero-to-peak).",
        ha="center", va="center", fontsize=9.5, color=palette["muted"],
    )

    def _fmt(value, fmt=".2f", suffix=""):
        try:
            value = float(value)
            if not np.isfinite(value):
                return "N/A"
            return f"{format(value, fmt)}{suffix}"
        except Exception:
            return "N/A"

    def _clean_label(value):
        return str(value or "not_available").replace("_", " ")

    def _style_axis(ax, title, xlabel="Time (s)", ylabel=""):
        ax.set_facecolor(palette["axis_bg"])
        if title:
            ax.set_title(title, fontsize=11.5, fontweight="bold", color=palette["text"], pad=8)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=9.6, color=palette["text"])
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9.6, color=palette["text"])
        ax.tick_params(axis="both", labelsize=9.0, colors=palette["text"])
        ax.grid(alpha=0.34, color=palette["grid"], linewidth=0.8, linestyle="--")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(palette["border"])
            spine.set_linewidth(0.95)

    def _style_legend(legend_obj):
        if legend_obj is None:
            return
        frame = legend_obj.get_frame()
        frame.set_facecolor("#0d1d31")
        frame.set_edgecolor("#3a638d")
        frame.set_alpha(0.94)
        for txt in legend_obj.get_texts():
            txt.set_color("#edf4ff")

    def _headroom(ax, top=0.14, bottom=0.20, floor_zero=False):
        """Leave room for the event labels (top) and the legend (bottom)."""
        lo, hi = ax.get_ylim()
        span = hi - lo if hi > lo else 1.0
        new_lo = lo - bottom * span
        if floor_zero:
            new_lo = min(0.0 - bottom * hi, new_lo) if lo >= 0 else new_lo
        ax.set_ylim(new_lo, hi + top * span)

    def _wrap_bullets(lines, width=70, max_bullets=3, max_lines=6):
        selected = [str(line).strip() for line in lines if str(line).strip()][:max_bullets]
        out = []
        for line in selected:
            out.extend(textwrap.fill(line, width=width, initial_indent="- ", subsequent_indent="  ",
                                     break_long_words=False, break_on_hyphens=False).splitlines())
        if len(out) > max_lines:
            out = out[: max_lines - 1] + ["  ..."]
        return "\n".join(out)

    t = np.asarray(result.times_uniform, dtype=float)
    t0 = float(t[0]) if t.size else 0.0
    t1 = float(t[-1]) if t.size else 0.0
    duration = max(t1 - t0, 1e-9)

    def _shade_key_regions(ax):
        """Shade steady, onset-build and release spans."""
        if t.size < 2:
            return
        stable_mask = np.asarray(result.stable_mask, dtype=bool)
        if stable_mask.size == t.size and np.any(stable_mask):
            for s, e in _contiguous_true_runs(stable_mask):
                ax.axvspan(float(t[s]), float(t[e]), color=palette["steady"], alpha=0.16, linewidth=0, zorder=0.5)
        if result.offset_present and np.isfinite(result.release_start_time_s):
            release_end = result.release_end_time_s
            if not np.isfinite(release_end):
                release_end = float(t[-1])
            ax.axvspan(float(result.release_start_time_s), float(release_end),
                       color=palette["release"], alpha=0.20, linewidth=0, zorder=0.5)
        if result.onset_present and np.isfinite(result.vibrato_emergence_time_s):
            onset_end = result.steady_start_time_s
            if not np.isfinite(onset_end):
                onset_end = min(float(t[-1]), float(result.vibrato_emergence_time_s) + 0.25)
            if onset_end > result.vibrato_emergence_time_s:
                ax.axvspan(float(result.vibrato_emergence_time_s), float(onset_end),
                           color=palette["onset"], alpha=0.20, linewidth=0, zorder=0.5)

    # ------------------------------------------------------------------
    # ROI-edge caution logic (display only)
    # ------------------------------------------------------------------
    edge_margin_s = max(0.12 * duration, 0.08)
    onset_near_left_edge = bool(
        result.onset_present and np.isfinite(result.vibrato_emergence_time_s)
        and (result.vibrato_emergence_time_s - t0) <= edge_margin_s
    )
    release_near_right_edge = bool(
        result.offset_present and np.isfinite(result.release_start_time_s)
        and (t1 - result.release_start_time_s) <= edge_margin_s
    )
    display_excerpt_kind = str(result.excerpt_kind)
    display_onset_present = bool(result.onset_present)
    display_offset_present = bool(result.offset_present)
    caution_lines = []

    if display_excerpt_kind == "full_episode" and onset_near_left_edge and release_near_right_edge:
        display_excerpt_kind = "cropped_steady_excerpt"
        display_onset_present = False
        display_offset_present = False
        caution_lines.append("Detected onset is too close to the start of the ROI.")
        caution_lines.append("Detected release is too close to the end of the ROI.")
    else:
        if onset_near_left_edge:
            display_onset_present = False
            caution_lines.append("Detected onset is too close to the start of the ROI.")
            if display_excerpt_kind == "full_episode":
                display_excerpt_kind = "steady_to_offset_excerpt"
            elif display_excerpt_kind == "onset_to_steady_excerpt":
                display_excerpt_kind = "steady_excerpt"
        if release_near_right_edge:
            display_offset_present = False
            caution_lines.append("Detected release is too close to the end of the ROI.")
            if display_excerpt_kind == "full_episode":
                display_excerpt_kind = "onset_to_steady_excerpt"
            elif display_excerpt_kind == "steady_to_offset_excerpt":
                display_excerpt_kind = "steady_excerpt"

    min_gap = max(0.05 * duration, 0.04)
    show_vet_line = bool(display_onset_present and np.isfinite(result.vibrato_emergence_time_s)
                         and (result.vibrato_emergence_time_s - t0) > min_gap)
    show_steady_line = bool(
        np.isfinite(result.steady_start_time_s)
        and (result.steady_start_time_s - t0) > min_gap
        and (t1 - result.steady_start_time_s) > min_gap
        and display_excerpt_kind not in {"steady_excerpt", "cropped_steady_excerpt", "likely_cropped_steady_excerpt"}
    )
    show_release_line = bool(display_offset_present and np.isfinite(result.release_start_time_s)
                             and (t1 - result.release_start_time_s) > min_gap)

    def _event_lines(ax, labels=True):
        # Different label heights, so markers close in time do not collide.
        if show_vet_line:
            _draw_event_line(ax, result.vibrato_emergence_time_s, palette["onset"], "Emergence" if labels else None, y=0.98)
        if show_steady_line:
            _draw_event_line(ax, result.steady_start_time_s, palette["steady"], "Steady" if labels else None, y=0.89)
        if show_release_line:
            _draw_event_line(ax, result.release_start_time_s, palette["release"], "Release" if labels else None, y=0.98)

    # ------------------------------------------------------------------
    # Panel A: observed pitch and reference
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _shade_key_regions(ax1)
    ax1.plot(t, result.pitch_uniform_hz, color=palette["pitch"], linewidth=1.45, label="Observed pitch", zorder=3)
    ax1.plot(t, result.reference_pitch_hz, color=palette["reference"], linewidth=2.15, label="Slow reference line", zorder=4)
    _style_axis(ax1, "A. Observed pitch and slow reference line", ylabel="Fundamental frequency (Hz)")
    _headroom(ax1, top=0.26)
    _event_lines(ax1)
    _style_legend(ax1.legend(loc="lower right", ncol=2, fontsize=8.6))

    # ------------------------------------------------------------------
    # Panel B: residual and vibrato component
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _shade_key_regions(ax2)
    ax2.fill_between(t, -result.dynamic_extent_cents, result.dynamic_extent_cents,
                     color=palette["extent"], alpha=0.22, label="± half-extent envelope", zorder=2)
    ax2.plot(t, result.residual_cents, color=palette["residual"], linewidth=1.05, alpha=0.85,
             label="Pitch minus reference line", zorder=3)
    ax2.plot(t, result.vibrato_component_cents, color=palette["vibrato_component"], linewidth=1.9,
             label="Vibrato component (2-15 Hz)", zorder=4)
    _style_axis(ax2, "B. Drift-removed contour and vibrato component",
                ylabel="Pitch re slow reference line (cents)")
    _headroom(ax2, top=0.05, bottom=0.26)
    _style_legend(ax2.legend(loc="lower right", ncol=2, fontsize=8.4))

    # ------------------------------------------------------------------
    # Panel C: half-extent and rate, each on its own axis
    # ------------------------------------------------------------------
    sub = gs[0, 2].subgridspec(2, 1, hspace=0.12)
    ax3 = fig.add_subplot(sub[0])
    ax3b = fig.add_subplot(sub[1], sharex=ax3)
    for axis in (ax3, ax3b):
        _shade_key_regions(axis)

    ax3.plot(t, result.dynamic_extent_cents, color=palette["extent"], linewidth=2.2, zorder=3)
    _style_axis(ax3, "C. Vibrato half-extent and rate over time", xlabel="", ylabel="Half-extent (cents)")
    ax3.tick_params(axis="x", labelbottom=False)
    finite_extent = np.asarray(result.dynamic_extent_cents, dtype=float)
    finite_extent = finite_extent[np.isfinite(finite_extent)]
    ax3.set_ylim(0.0, 1.48 * float(np.max(finite_extent)) if finite_extent.size and np.max(finite_extent) > 0 else 1.0)
    _event_lines(ax3)

    ax3b.plot(t, result.dynamic_rate_hz, color=palette["rate"], linewidth=2.0, zorder=4)
    _style_axis(ax3b, "", xlabel="Time (s); rate is shown only where vibrato is present", ylabel="Rate (Hz)")
    finite_rate = np.asarray(result.dynamic_rate_hz, dtype=float)
    finite_rate = finite_rate[np.isfinite(finite_rate)]
    if finite_rate.size:
        lo, hi = float(np.min(finite_rate)), float(np.max(finite_rate))
        pad = max(0.25, 0.15 * (hi - lo))
        ax3b.set_ylim(lo - pad, hi + pad)
    else:
        ax3b.text(0.5, 0.5, "No vibrato rate available", transform=ax3b.transAxes, ha="center", va="center",
                  fontsize=9.5, color=palette["muted"])
    _event_lines(ax3b, labels=False)

    # ------------------------------------------------------------------
    # Panel D: relative half-extent, closeness to the stable core, stable samples
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    _shade_key_regions(ax4)
    if np.any(result.stable_mask):
        stable_band = np.where(result.stable_mask, 1.0, np.nan)
        ax4.fill_between(t, 0, stable_band, color=palette["steady"], alpha=0.30, step="mid",
                         label="Detected stable samples", zorder=1)
    ax4.plot(t, result.modulation_energy, color=palette["energy"], linewidth=2.0,
             label="Relative half-extent (÷ 75th percentile, clipped at 1)", zorder=3)
    ax4.plot(t, result.stability_score, color=palette["stability"], linewidth=2.1,
             label="Closeness of extent and rate to the stable core", zorder=4)
    ax4.set_ylim(-0.42, 1.38)
    ax4.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    _style_axis(ax4, "D. Relative half-extent and steady-state detection", ylabel="Normalised value (0-1)")
    _event_lines(ax4)
    _style_legend(ax4.legend(loc="lower center", ncol=1, fontsize=8.4))

    # ------------------------------------------------------------------
    # Panel E: FM and AM components, or the phase timeline
    # ------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])

    if result.amplitude_component_db is not None and np.any(np.isfinite(result.amplitude_component_db)):
        _shade_key_regions(ax5)
        pitch_mod_z = np.asarray(result.vibrato_component_cents, dtype=float).copy()
        amp_mod_z = np.asarray(result.amplitude_component_db, dtype=float).copy()
        for series in (pitch_mod_z, amp_mod_z):
            valid = np.isfinite(series)
            if np.sum(valid) >= 3:
                series[valid] = (series[valid] - np.mean(series[valid])) / (np.std(series[valid]) + 1e-12)
        ax5.plot(t, pitch_mod_z, color=palette["vibrato_component"], linewidth=1.9, label="FM: vibrato component", zorder=3)
        ax5.plot(t, amp_mod_z, color=palette["amplitude"], linewidth=1.9, label="AM: RMS-envelope component", zorder=4)
        _style_axis(ax5, "E. FM and AM components (each z-scored)", ylabel="Standard deviations (z)")
        _headroom(ax5, top=0.30, bottom=0.22)
        _style_legend(ax5.legend(loc="lower right", ncol=2, fontsize=8.4))
        annotation = (
            f"FM-AM correlation r = {_fmt(result.amplitude_coupling_r, '.3f')} ({_clean_label(result.amplitude_coupling_label)})\n"
            f"AM lag after FM = {_fmt(result.amplitude_coupling_lag_s, '.3f', ' s')}   "
            f"phase locking PLV = {_fmt(result.amfm_phase_locking_value, '.2f')} ({_clean_label(result.amfm_phase_stability_label)})"
        )
        ax5.text(0.015, 0.975, annotation, transform=ax5.transAxes, ha="left", va="top", fontsize=8.6,
                 color=palette["text"], zorder=6,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1d31", edgecolor="#3a638d", alpha=0.95))
    else:
        _style_axis(ax5, "E. Phase timeline", ylabel="")
        ax5.grid(False)
        if t.size:
            ax5.set_xlim(t0, t1)
        ax5.set_ylim(0, 1)
        ax5.set_yticks([])
        handles, seen = [], set()
        for phase in result.phases:
            ax5.axvspan(phase.start_time_s, phase.end_time_s, ymin=0.52, ymax=0.90,
                        color=phase.color, alpha=0.95, linewidth=0)
            if phase.name not in seen:
                seen.add(phase.name)
                handles.append(Patch(facecolor=phase.color, edgecolor="none",
                                     label=_PHASE_DISPLAY_NAMES.get(phase.name, phase.name.replace("_", " "))))
            # Name inside the band only where it fits.
            if (phase.end_time_s - phase.start_time_s) >= 0.22 * duration:
                ax5.text(0.5 * (phase.start_time_s + phase.end_time_s), 0.71,
                         _PHASE_DISPLAY_NAMES.get(phase.name, phase.name.replace("_", " ")),
                         ha="center", va="center", fontsize=9.0, color="#07111f", fontweight="bold")
        if handles:
            _style_legend(ax5.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.6,
                                     bbox_to_anchor=(0.5, 0.03), title="Phases (colour key)"))
            ax5.get_legend().get_title().set_color(palette["text"])
        else:
            ax5.text(0.5, 0.5, "No phase could be labelled", transform=ax5.transAxes, ha="center", va="center",
                     fontsize=9.5, color=palette["muted"])

    # ------------------------------------------------------------------
    # Panel F: summary
    # ------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(palette["axis_bg"])
    ax6.set_xticks([])
    ax6.set_yticks([])
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    for spine in ax6.spines.values():
        spine.set_color(palette["border"])
        spine.set_linewidth(0.95)
    ax6.set_title("F. Dynamics summary", fontsize=11.5, fontweight="bold", color=palette["text"], pad=8)

    # Stability gauge (0-100).
    gauge_ax = ax6.inset_axes([0.06, 0.865, 0.88, 0.045])
    gauge_ax.imshow(np.linspace(0, 1, 256).reshape(1, 256), extent=(0, 100, 0, 1), aspect="auto",
                    cmap=LinearSegmentedColormap.from_list("stability_gauge_clean", ["#ef4444", "#f59e0b", "#10b981"]))
    gauge_ax.set_xlim(0, 100)
    gauge_ax.set_ylim(0, 1)
    gauge_ax.set_yticks([])
    gauge_ax.set_xticks([0, 25, 50, 75, 100])
    gauge_ax.tick_params(axis="x", labelsize=7.8, colors=palette["muted"], length=2)
    for spine in gauge_ax.spines.values():
        spine.set_visible(False)
    score = float(result.stability_index) if np.isfinite(result.stability_index) else np.nan
    if np.isfinite(score):
        gauge_ax.axvline(float(np.clip(score, 0, 100)), color="#edf4ff", linewidth=2.6)
    ax6.text(0.06, 0.955, "Stability index (0-100): " + (_fmt(score, ".1f") if np.isfinite(score) else "not available"),
             transform=ax6.transAxes, ha="left", va="center", fontsize=9.6, fontweight="bold", color=palette["text"])

    onset_text = "observed" if display_onset_present else "not observed in ROI"
    offset_text = "observed" if display_offset_present else "not observed in ROI"
    share = getattr(result, "straight_tone_share", np.nan)
    summary_rows = [
        ["Pattern", _clean_label(result.dynamic_label)],
        ["Excerpt", _clean_label(display_excerpt_kind)],
        ["Onset evidence", onset_text],
        ["Offset evidence", offset_text],
        ["Fragmentation (0-100)", _fmt(result.fragmentation_index, ".1f")],
        ["Straight-tone share of ROI", _fmt(100.0 * share if np.isfinite(share) else np.nan, ".0f", " %")],
        ["Phase-slip continuity (0-100)", _fmt(result.phase_slip_continuity_index, ".1f")],
        ["Phase-dynamic cont. (0-100)", _fmt(result.phase_dynamic_continuity_index, ".1f")],
        ["Stable mean rate", _fmt(result.stable_mean_rate_hz, ".2f", " Hz")],
        ["Stable mean half-extent", _fmt(result.stable_mean_extent_cents, ".1f", " cents")],
        ["Stable CV of rate", _fmt(result.stable_cv_rate_percent, ".1f", " %")],
        ["Stable CV of half-extent", _fmt(result.stable_cv_extent_percent, ".1f", " %")],
        ["FM-AM correlation r", _fmt(result.amplitude_coupling_r, ".3f")],
        ["AM/FM phase locking (PLV)", _fmt(result.amfm_phase_locking_value, ".2f")],
    ]
    table_ax = ax6.inset_axes([0.04, 0.265, 0.92, 0.525])
    table_ax.axis("off")
    tbl = table_ax.table(cellText=summary_rows, colLabels=["Measure", "Value"], loc="upper left",
                         cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1], colWidths=[0.55, 0.45])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.2)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#365f8a")
        cell.set_linewidth(0.65)
        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(fontweight="bold", color="#edf4ff")
        else:
            cell.set_facecolor("#0b1a2e" if row % 2 == 1 else "#10243a")
            cell.set_text_props(color="#edf4ff" if col == 1 else "#c9d8ee",
                                fontweight="bold" if col == 1 else "normal")

    feedback_lines = []
    if caution_lines:
        feedback_lines.append("ROI caution: " + " ".join(caution_lines))
    for line in result.teacher_feedback_lines:
        if line not in feedback_lines:
            feedback_lines.append(line)
    feedback_text = (_wrap_bullets(feedback_lines, width=78, max_bullets=3, max_lines=5)
                     if feedback_lines else "- Dynamic interpretation unavailable for this excerpt.")
    ax6.text(0.04, 0.235, "Feedback", transform=ax6.transAxes, ha="left", va="top",
             fontsize=9.6, fontweight="bold", color=palette["text"])
    ax6.text(0.04, 0.190, feedback_text, transform=ax6.transAxes, ha="left", va="top",
             fontsize=8.4, color="#edf4ff", linespacing=1.15)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    if save_path is None:
        save_path = "vibrato_dynamics_analysis.png"

    # Fixed canvas: every figure has the same pixel size.
    fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path
