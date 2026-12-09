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
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Resample a contour to a uniform time grid.

    Supported interpolation methods:
    - linear
    - pchip
    - cubic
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

    return t_uniform, np.asarray(y_uniform, dtype=float)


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
) -> np.ndarray:
    """Return the known amplitude gain of the linear preprocessing chain.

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
    the higher-level analysis function.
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
) -> Tuple[bool, str]:
    """
    Validate a raw release candidate.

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
    weakened_after = weakened_after or (
        np.isfinite(post_stable_fraction) and post_stable_fraction <= 0.15
    )

    if not active_before:
        return False, "Pre-release context does not show a clearly active vibrato phase."
    if not weakened_after:
        return False, "Post-release context does not show sustained weakening or destabilization."

    return True, ""


def _build_phase_sequence(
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


def _compute_fragmentation_index(phases: List[DynamicPhase], stable_mask: np.ndarray) -> float:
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
) -> float:
    """
    Compute a 0-100 stability index.

    Higher values mean the vibrato is more stable in its steady state and less
    fragmented over the excerpt.
    """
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


def _compute_drift_rate(times_uniform: np.ndarray, reference_pitch_hz: np.ndarray) -> float:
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
    """
    lines: List[str] = []
    notes: List[str] = []

    if excerpt_kind == "cropped_steady_excerpt":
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


def analyze_vibrato_dynamics(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    audio_signal: Optional[np.ndarray] = None,
    sr: Optional[float] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> VibratoDynamicsResult:
    """
    End-to-end dynamic vibrato analysis.

    This version includes ROI-edge protection so a cropped steady-state selection
    is not incorrectly interpreted as a full vibrato episode.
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
    stability_index = _compute_stability_index(stable_cv_rate, stable_cv_extent, fragmentation_index)
    drift_rate = _compute_drift_rate(t, dyn["reference_pitch_hz"])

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
    cmap = LinearSegmentedColormap.from_list(
        "dynamics_dark_panel_grad",
        ["#0a1728", "#0d1b2f"],
    )
    grad = np.linspace(0, 1, 256).reshape(256, 1)
    ax.imshow(
        grad,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        interpolation="bicubic",
        alpha=alpha,
        zorder=0,
    )


def _shade_phases(ax, result: VibratoDynamicsResult):
    """Shade phase regions across a timeline plot."""
    for phase in result.phases:
        ax.axvspan(phase.start_time_s, phase.end_time_s, color=phase.color, alpha=0.10, linewidth=0)


def _draw_event_line(ax, x: float, color: str, label: Optional[str] = None, linestyle: str = "--"):
    """Draw a labeled vertical marker when time is valid."""
    if np.isfinite(x):
        ax.axvline(x, color=color, linestyle=linestyle, linewidth=1.6, alpha=0.9)
        if label:
            ax.annotate(
                f"{label}",
                xy=(x, 0.98),
                xycoords=("data", "axes fraction"),
                xytext=(2, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8,
                fontweight="bold",
                color=color,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.70, pad=0.2),
                clip_on=False,
            )


# -----------------------------------------------------------------------------
# Main plotting function
# -----------------------------------------------------------------------------


def plot_vibrato_dynamics_panel(
    result: VibratoDynamicsResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Create a clean multi-panel figure summarizing the dynamic vibrato analysis.

    This version follows the redesigned Vibrato Scope 2.0 report style:
    - 2 x 3 layout;
    - reduced text density;
    - simplified phase shading;
    - FM-AM correlation and AM/FM phase locking shown as separate descriptors;
    - compact right-side Dynamics Summary card.
    """
    import textwrap

    base_name = os.path.basename(filename) if filename else "Vibrato Dynamics"

    fig = plt.figure(figsize=(18.5, 11.4), facecolor="#07111f")
    gs = GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[1.0, 1.05],
        hspace=0.36,
        wspace=0.22,
    )

    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.065)

    fig.suptitle(
        f"VibratoScope - Dynamic Vibrato Analysis\n{base_name}",
        fontsize=18,
        fontweight="bold",
        color="#edf4ff",
        y=0.965,
    )

    fig.text(
        0.035,
        0.970,
        "∿  VibratoScope",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#dbeafe",
    )

    palette = {
        "pitch": "#38bdf8",
        "reference": "#f97316",
        "residual": "#94a3b8",
        "vibrato_component": "#60a5fa",
        "extent": "#22d3ee",
        "rate": "#f59e0b",
        "energy": "#2dd4bf",
        "stability": "#8b5cf6",
        "amplitude": "#ec4899",
        "steady": "#2a9d8f",
        "release": "#ec4899",
        "onset": "#f59e0b",
        "grid": "#35506d",
        "text": "#edf4ff",
        "muted": "#9fb5d6",
        "axis_bg": "#0a1728",
        "card": "#0d1b2f",
        "card_alt": "#10243a",
        "border": "#365f8a",
    }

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
        ax.set_title(title, fontsize=11.2, fontweight="bold", color=palette["text"], pad=9)
        ax.set_xlabel(xlabel, fontsize=9.2, color=palette["text"])
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9.2, color=palette["text"])
        ax.tick_params(axis="both", labelsize=8.4, colors=palette["text"])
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

    def _wrap_bullets(lines, width=70, max_bullets=3, max_lines=7):
        selected = []
        for line in lines:
            line = str(line).strip()
            if line:
                selected.append(line)
            if len(selected) >= max_bullets:
                break

        out = []
        for line in selected:
            wrapped = textwrap.fill(
                line,
                width=width,
                initial_indent="• ",
                subsequent_indent="  ",
                break_long_words=False,
                break_on_hyphens=False,
            )
            out.extend(wrapped.splitlines())

        if len(out) > max_lines:
            out = out[: max_lines - 1] + ["• ..."]

        return "\n".join(out)

    def _shade_key_regions(ax):
        """
        Shade only the most interpretable regions.

        This avoids the visual clutter caused by many thin phase bands.
        """
        t = np.asarray(result.times_uniform, dtype=float)

        if t.size < 2:
            return

        # Stable intervals
        stable_mask = np.asarray(result.stable_mask, dtype=bool)
        if stable_mask.size == t.size and np.any(stable_mask):
            for s, e in _contiguous_true_runs(stable_mask):
                ax.axvspan(
                    float(t[s]),
                    float(t[e]),
                    color=palette["steady"],
                    alpha=0.10,
                    linewidth=0,
                    zorder=0.5,
                )

        # Release region, only if validated
        if result.offset_present and np.isfinite(result.release_start_time_s):
            release_end = result.release_end_time_s
            if not np.isfinite(release_end):
                release_end = float(t[-1])
            ax.axvspan(
                float(result.release_start_time_s),
                float(release_end),
                color=palette["release"],
                alpha=0.08,
                linewidth=0,
                zorder=0.5,
            )

        # Onset region, only if validated
        if result.onset_present and np.isfinite(result.vibrato_emergence_time_s):
            onset_end = result.steady_start_time_s
            if not np.isfinite(onset_end):
                onset_end = min(float(t[-1]), float(result.vibrato_emergence_time_s) + 0.25)
            if onset_end > result.vibrato_emergence_time_s:
                ax.axvspan(
                    float(result.vibrato_emergence_time_s),
                    float(onset_end),
                    color=palette["onset"],
                    alpha=0.07,
                    linewidth=0,
                    zorder=0.5,
                )

    def _draw_score_gauge(ax, score, title="Stability gauge"):
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(
            0.00, 0.98,
            title,
            ha="left",
            va="top",
            fontsize=10.0,
            fontweight="bold",
            color="#edf4ff",
            transform=ax.transAxes,
        )

        gauge_ax = ax.inset_axes([0.00, 0.56, 1.00, 0.22])
        gauge_ax.axis("off")
        gauge_ax.set_xlim(0, 1)
        gauge_ax.set_ylim(0, 1)

        gauge_grad = np.linspace(0, 1, 256).reshape(1, 256)
        gauge_cmap = LinearSegmentedColormap.from_list(
            "stability_gauge_clean",
            ["#ef4444", "#f59e0b", "#10b981"],
        )

        gauge_ax.imshow(
            gauge_grad,
            extent=(0, 1, 0.28, 0.78),
            aspect="auto",
            cmap=gauge_cmap,
            alpha=0.92,
            interpolation="bicubic",
        )

        if np.isfinite(score):
            score = float(np.clip(score, 0.0, 100.0))
            xm = score / 100.0

            gauge_ax.axvline(
                xm,
                ymin=0.08,
                ymax=0.96,
                color="#edf4ff",
                linewidth=2.1,
            )

            gauge_ax.text(
                xm,
                1.02,
                f"{score:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#edf4ff",
                transform=gauge_ax.transAxes,
            )

        ax.text(
            0.00, 0.46,
            "less stable",
            ha="left",
            va="top",
            fontsize=7.2,
            color="#b7c9e6",
            transform=ax.transAxes,
        )

        ax.text(
            1.00, 0.46,
            "more stable",
            ha="right",
            va="top",
            fontsize=7.2,
            color="#b7c9e6",
            transform=ax.transAxes,
        )

    # ------------------------------------------------------------------
    # ROI-edge caution logic
    # ------------------------------------------------------------------
    t = np.asarray(result.times_uniform, dtype=float)
    t0 = float(t[0]) if t.size else 0.0
    t1 = float(t[-1]) if t.size else 0.0
    duration = max(t1 - t0, 1e-9)
    edge_margin_s = max(0.12 * duration, 0.08)

    onset_near_left_edge = bool(
        result.onset_present
        and np.isfinite(result.vibrato_emergence_time_s)
        and (result.vibrato_emergence_time_s - t0) <= edge_margin_s
    )

    release_near_right_edge = bool(
        result.offset_present
        and np.isfinite(result.release_start_time_s)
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

    show_vet_line = bool(
        display_onset_present
        and np.isfinite(result.vibrato_emergence_time_s)
        and (result.vibrato_emergence_time_s - t0) > max(0.05 * duration, 0.04)
    )

    show_steady_line = bool(
        np.isfinite(result.steady_start_time_s)
        and (result.steady_start_time_s - t0) > max(0.05 * duration, 0.04)
        and (t1 - result.steady_start_time_s) > max(0.05 * duration, 0.04)
        and display_excerpt_kind not in {
            "steady_excerpt",
            "cropped_steady_excerpt",
            "likely_cropped_steady_excerpt",
        }
    )

    show_release_line = bool(
        display_offset_present
        and np.isfinite(result.release_start_time_s)
        and (t1 - result.release_start_time_s) > max(0.05 * duration, 0.04)
    )

    # ------------------------------------------------------------------
    # Panel A: observed pitch and reference
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _add_gradient_background(ax1, color_top="#ffffff", color_bottom="#eff6ff")
    _shade_key_regions(ax1)

    ax1.plot(
        result.times_uniform,
        result.pitch_uniform_hz,
        color=palette["pitch"],
        linewidth=1.45,
        label="Observed pitch",
        zorder=3,
    )
    ax1.plot(
        result.times_uniform,
        result.reference_pitch_hz,
        color=palette["reference"],
        linewidth=2.15,
        label="Slow reference line",
        zorder=4,
    )

    if show_vet_line:
        _draw_event_line(ax1, result.vibrato_emergence_time_s, palette["onset"], "VET")
    if show_steady_line:
        _draw_event_line(ax1, result.steady_start_time_s, palette["steady"], "Steady")
    if show_release_line:
        _draw_event_line(ax1, result.release_start_time_s, palette["release"], "Release")

    _style_axis(ax1, "Observed pitch and slow reference line", ylabel="Frequency (Hz)")
    leg1 = ax1.legend(loc="lower center", ncol=2, fontsize=7.4)
    _style_legend(leg1)

    # ------------------------------------------------------------------
    # Panel B: residual and vibrato component
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _add_gradient_background(ax2, color_top="#ffffff", color_bottom="#f8f9ff")
    _shade_key_regions(ax2)

    ax2.plot(
        result.times_uniform,
        result.residual_cents,
        color=palette["residual"],
        linewidth=1.05,
        alpha=0.78,
        label="Drift-removed residual",
        zorder=3,
    )
    ax2.plot(
        result.times_uniform,
        result.vibrato_component_cents,
        color=palette["vibrato_component"],
        linewidth=1.95,
        label="Vibrato component",
        zorder=4,
    )
    ax2.fill_between(
        result.times_uniform,
        -result.dynamic_extent_cents,
        result.dynamic_extent_cents,
        color=palette["extent"],
        alpha=0.14,
        label="Extent envelope",
        zorder=2,
    )

    _style_axis(ax2, "Drift-removed contour and vibrato component", ylabel="Cents")
    leg2 = ax2.legend(loc="lower center", ncol=2, fontsize=7.2)
    _style_legend(leg2)

    # ------------------------------------------------------------------
    # Panel C: continuous extent and rate
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    _add_gradient_background(ax3, color_top="#ffffff", color_bottom="#f6fbff")
    _shade_key_regions(ax3)

    ax3.plot(
        result.times_uniform,
        result.dynamic_extent_cents,
        color=palette["extent"],
        linewidth=2.35,
        label="Dynamic extent",
        zorder=3,
    )
    ax3.fill_between(
        result.times_uniform,
        0,
        result.dynamic_extent_cents,
        color=palette["extent"],
        alpha=0.13,
        zorder=2,
    )

    ax3.set_ylabel("Extent (cents)", color=palette["extent"], fontsize=8.8)
    ax3.tick_params(axis="y", colors=palette["extent"], labelsize=8.0)

    ax3b = ax3.twinx()
    ax3b.plot(
        result.times_uniform,
        result.dynamic_rate_hz,
        color=palette["rate"],
        linewidth=2.0,
        label="Dynamic rate",
        zorder=4,
    )
    ax3b.fill_between(
        result.times_uniform,
        0,
        result.dynamic_rate_hz,
        color=palette["rate"],
        alpha=0.08,
        zorder=1,
    )
    ax3b.set_ylabel("Rate (Hz)", color=palette["rate"], fontsize=8.8)
    ax3b.tick_params(axis="y", colors=palette["rate"], labelsize=8.0)
    ax3b.spines["right"].set_color("#fbbf24")

    if show_vet_line:
        _draw_event_line(ax3, result.vibrato_emergence_time_s, palette["onset"], "VET")
    if show_steady_line:
        _draw_event_line(ax3, result.steady_start_time_s, palette["steady"], "Steady")
    if show_release_line:
        _draw_event_line(ax3, result.release_start_time_s, palette["release"], "Release")

    _style_axis(ax3, "Continuous vibrato extent and rate", ylabel="")
    lines_a, labels_a = ax3.get_legend_handles_labels()
    lines_b, labels_b = ax3b.get_legend_handles_labels()
    leg3 = ax3.legend(lines_a + lines_b, labels_a + labels_b, loc="lower center", ncol=2, fontsize=7.4)
    _style_legend(leg3)

    # ------------------------------------------------------------------
    # Panel D: energy and stability
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    _add_gradient_background(ax4, color_top="#ffffff", color_bottom="#fbf7ff")
    _shade_key_regions(ax4)

    ax4.plot(
        result.times_uniform,
        result.modulation_energy,
        color=palette["energy"],
        linewidth=2.0,
        label="Modulation energy",
        zorder=3,
    )
    ax4.plot(
        result.times_uniform,
        result.stability_score,
        color=palette["stability"],
        linewidth=2.25,
        label="Stability score",
        zorder=4,
    )
    ax4.fill_between(
        result.times_uniform,
        0,
        result.stability_score,
        color=palette["stability"],
        alpha=0.12,
        zorder=2,
    )

    if np.any(result.stable_mask):
        stable_band = np.where(result.stable_mask, 1.0, np.nan)
        ax4.fill_between(
            result.times_uniform,
            0,
            stable_band,
            color=palette["steady"],
            alpha=0.15,
            label="Detected stable samples",
            zorder=1,
        )

    if show_vet_line:
        _draw_event_line(ax4, result.vibrato_emergence_time_s, palette["onset"], "VET")
    if show_steady_line:
        _draw_event_line(ax4, result.steady_start_time_s, palette["steady"], "Steady")
    if show_release_line:
        _draw_event_line(ax4, result.release_start_time_s, palette["release"], "Release")

    ax4.set_ylim(-0.02, 1.08)
    _style_axis(ax4, "Energy, stability, and steady-state detection", ylabel="Normalized score")
    leg4 = ax4.legend(loc="lower left", fontsize=7.4)
    _style_legend(leg4)

    # ------------------------------------------------------------------
    # Panel E: FM-AM correlation and AM/FM phase locking
    # ------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])
    _add_gradient_background(ax5, color_top="#ffffff", color_bottom="#fff8fb")
    _shade_key_regions(ax5)

    if result.amplitude_component_db is not None and np.any(np.isfinite(result.amplitude_component_db)):
        pitch_mod_z = np.asarray(result.vibrato_component_cents, dtype=float).copy()
        amp_mod_z = np.asarray(result.amplitude_component_db, dtype=float).copy()

        valid_p = np.isfinite(pitch_mod_z)
        valid_a = np.isfinite(amp_mod_z)

        if np.sum(valid_p) >= 3:
            pitch_mod_z[valid_p] = (
                (pitch_mod_z[valid_p] - np.nanmean(pitch_mod_z[valid_p]))
                / (np.nanstd(pitch_mod_z[valid_p]) + 1e-12)
            )

        if np.sum(valid_a) >= 3:
            amp_mod_z[valid_a] = (
                (amp_mod_z[valid_a] - np.nanmean(amp_mod_z[valid_a]))
                / (np.nanstd(amp_mod_z[valid_a]) + 1e-12)
            )

        ax5.plot(
            result.times_uniform,
            pitch_mod_z,
            color=palette["vibrato_component"],
            linewidth=1.95,
            label="FM component (z)",
            zorder=3,
        )
        ax5.plot(
            result.times_uniform,
            amp_mod_z,
            color=palette["amplitude"],
            linewidth=1.95,
            label="AM component (z)",
            zorder=4,
        )

        _style_axis(ax5, "FM-AM correlation", ylabel="Normalized component")

        phase_label = _clean_label(result.amfm_phase_stability_label)
        corr_label = _clean_label(result.amplitude_coupling_label)

        annotation = (
            f"r = {_fmt(result.amplitude_coupling_r, '.3f')} | {corr_label}\n"
            f"AM/FM phase locking: PLV = {_fmt(result.amfm_phase_locking_value, '.2f')} | {phase_label}"
        )

        # Keep the FM-AM annotation outside the plotting field
        # so it does not cover the modulation curves.
        ax5.text(
            0.5,
            -0.23,
            annotation,
            transform=ax5.transAxes,
            ha="center",
            va="top",
            fontsize=7.4,
            color="#334155",
            bbox=dict(
                boxstyle="round,pad=0.30",
                facecolor="white",
                edgecolor="#cfd8dc",
                alpha=0.94,
            ),
            clip_on=False,
            zorder=5,
        )

        leg5 = ax5.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=2,
            fontsize=7.4,
        )
        _style_legend(leg5)

    else:
        _style_axis(ax5, "Dynamic phase timeline", ylabel="")
        ax5.set_xlim(result.times_uniform[0], result.times_uniform[-1])
        ax5.set_ylim(0, 1)
        ax5.set_yticks([])

        for phase in result.phases:
            ax5.axvspan(
                phase.start_time_s,
                phase.end_time_s,
                ymin=0.28,
                ymax=0.78,
                color=phase.color,
                alpha=0.62,
                linewidth=0,
            )
            xc = 0.5 * (phase.start_time_s + phase.end_time_s)
            ax5.text(
                xc,
                0.53,
                phase.name.replace("_", "\n"),
                ha="center",
                va="center",
                fontsize=7.4,
                color="#0f172a",
                fontweight="bold",
            )

    # ------------------------------------------------------------------
    # Panel F: clean Dynamics Summary card
    # ------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    _add_gradient_background(ax6, color_top="#ffffff", color_bottom="#f7fbff")
    ax6.axis("off")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)

    ax6.text(
        0.05,
        0.965,
        "Dynamics Summary",
        transform=ax6.transAxes,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=palette["text"],
    )

    gauge_ax = ax6.inset_axes([0.07, 0.770, 0.86, 0.145])
    _draw_score_gauge(gauge_ax, result.stability_index, title="Stability gauge")

    onset_text = "observed" if display_onset_present else "not observed in ROI"
    offset_text = "observed" if display_offset_present else "not observed in ROI"

    summary_rows = [
        ["Pattern", _clean_label(result.dynamic_label)],
        ["Excerpt", _clean_label(display_excerpt_kind)],
        ["Onset evidence", onset_text],
        ["Offset evidence", offset_text],
        ["Fragmentation", _fmt(result.fragmentation_index, ".1f")],
        ["Phase-slip cont.", _fmt(result.phase_slip_continuity_index, ".1f")],
        ["Phase-dyn cont.", _fmt(result.phase_dynamic_continuity_index, ".1f")],
        ["Mean rate", _fmt(result.stable_mean_rate_hz, ".2f", " Hz")],
        ["Mean extent", _fmt(result.stable_mean_extent_cents, ".2f", " cents")],
        ["Stable CV rate", _fmt(result.stable_cv_rate_percent, ".1f", "%")],
        ["Stable CV extent", _fmt(result.stable_cv_extent_percent, ".1f", "%")],
        ["FM-AM r", _fmt(result.amplitude_coupling_r, ".3f")],
        ["AM/FM PLV", _fmt(result.amfm_phase_locking_value, ".2f")],
    ]

    table_ax = ax6.inset_axes([0.05, 0.325, 0.90, 0.405])
    table_ax.axis("off")

    tbl = table_ax.table(
        cellText=summary_rows,
        colLabels=["Metric", "Value"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.8)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#365f8a")
        cell.set_linewidth(0.65)

        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(fontweight="bold", color="#edf4ff")
        else:
            cell.set_facecolor("#0b1a2e" if row % 2 == 1 else "#10243a")
            if col == 1:
                cell.set_text_props(color="#dbeafe", fontweight="bold")
            else:
                cell.set_text_props(color="#b7c9e6")

    feedback_lines = []

    if caution_lines:
        feedback_lines.append("ROI caution: " + " ".join(caution_lines))

    for line in result.teacher_feedback_lines:
        if line not in feedback_lines:
            feedback_lines.append(line)

    if feedback_lines:
        feedback_text = _wrap_bullets(feedback_lines, width=72, max_bullets=3, max_lines=7)
    else:
        feedback_text = "• Dynamic interpretation unavailable for this excerpt."

    feedback_ax = ax6.inset_axes([0.05, 0.090, 0.90, 0.185])
    feedback_ax.axis("off")
    feedback_ax.text(
        0.00,
        1.00,
        "Feedback",
        transform=feedback_ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=palette["text"],
    )
    feedback_ax.text(
        0.00,
        0.78,
        feedback_text,
        transform=feedback_ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#edf4ff",
        linespacing=1.13,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#0b1a2e",
            edgecolor="#365f8a",
            alpha=0.98,
        ),
    )

    ax6.text(
        0.05,
        0.030,
        "FM-AM correlation and AM/FM phase locking are reported as separate descriptors.",
        transform=ax6.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        color="#b7c9e6",
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    if save_path is None:
        save_path = "vibrato_dynamics_analysis.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path
