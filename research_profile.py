from __future__ import annotations

"""
research_Profile.py
=====================

Research-oriented vibrato Profile module for Vibrato Scope.

This module is intentionally different from the dynamic contour module.
It works mainly in the cycle domain, using HoE / rHE time series, robust
full-vs-steady comparison, descriptive trend descriptors, explicit phase
summaries, Profile labels, onset-transition duration descriptors, and QC flags.

Important
---------
This module does not implement Nestorova(2025)-style 4PL fitting, AIC, BIC, or formal
model comparison. The trend labels are descriptive rule-based descriptors only.

Main goals
----------
1. Support note-level research on already segmented notes or ROIs.
2. Export metrics that are easy to compare across many files.
3. Preserve interpretability and avoid opaque classification logic.
4. Complement, rather than replace, the existing cycle, regularity, and
   dynamic vibrato modules.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

from scipy.interpolate import interp1d, PchipInterpolator
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter

from utils import make_uniform_time_grid, refine_extremum_parabolic, interpolate_local_quadratic

RESEARCH_HOE_LABEL = "HoE (research half-extent)"
RESEARCH_RHE_LABEL = "rHE (research relative half-extent)"

RESEARCH_HOE_DESCRIPTION = (
    "HoE = cycle-domain half-extent computed as half of the distance between "
    "successive extrema. This is a research/Profile descriptor, not the same "
    "as Dynamic Extent or the Final Analysis extent summary."
)

RESEARCH_RHE_DESCRIPTION = (
    "rHE = cycle-domain relative half-extent computed from the deviation of "
    "successive extrema around an independently estimated intended middle line. "
    "This is a research/Profile descriptor, not the same as Dynamic Extent or "
    "the Final Analysis extent summary."
)


def _research_metric_description(name: str) -> str:
    key = str(name or "").strip().lower()
    if key == "hoe":
        return RESEARCH_HOE_DESCRIPTION
    if key == "rhe":
        return RESEARCH_RHE_DESCRIPTION
    if key == "rate":
        return (
            "Rate = cycle-domain rate estimated from the research/Profile "
            "half-cycle series."
        )
    return ""

RESEARCH_PROFILE_DEFAULTS: Dict[str, float | str | bool] = {
    "resample_fs": 100.0,
    "resample_method": "linear",  # linear | pchip | cubic

    "reference_window_s": 0.45,
    "reference_savgol_ms": 251.0,
    "reference_savgol_polyorder": 2,

    "bandpass_low_hz": 2.0,
    "bandpass_high_hz": 15.0,
    "bandpass_order": 4,
    "post_bandpass_savgol_ms": 61.0,
    "post_bandpass_savgol_polyorder": 2,

    "peak_prominence_cents": 8.0,
    "peak_distance_samples": 5,

    "steady_window_cycles": 5,
    "steady_max_cv_rate_percent": 9.0,
    "steady_max_cv_hoe_percent": 16.0,
    "steady_max_cv_rhe_percent": 18.0,
    "steady_min_cycles": 4,

    "min_cycles_for_analysis": 6,
    "min_note_duration_s": 0.35,
    "weak_vibrato_threshold_cents": 8.0,

    "onset_activity_ratio": 0.55,
    "release_activity_ratio": 0.60,
    "edge_guard_cycles": 2,

    # ---- original descriptor-based analysis ----
    "trend_trim_cycles": 2,
    "trend_savgol_window_cycles": 7,
    "trend_savgol_polyorder": 2,
    "plateau_tol_ratio": 0.15,
    "plateau_min_cycles": 4,
    "rise_drop_ratio": 0.18,
    "strong_slope_cents_per_s": 6.0,
    "strong_slope_rate_hz_per_s": 0.25,
    "plateau_tol_floor_rate_hz": 0.2,
    "monotonicity_threshold": 0.60,

    # ---- new independent intended-middle-line settings for rHE ----
    "intended_midline_window_cycles": 9,
    "intended_midline_polyorder": 2,
}


@dataclass
class ResearchPhase:
    name: str
    start_idx: int
    end_idx: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    n_cycles: int
    mean_rate_hz: float = np.nan
    mean_hoe_cents: float = np.nan
    mean_rhe_cents: float = np.nan
    cv_rate_percent: float = np.nan
    cv_hoe_percent: float = np.nan
    cv_rhe_percent: float = np.nan
    notes: str = ""


@dataclass
class TrendDescriptorSummary:
    target_name: str
    n_points: int
    trimmed_n_points: int
    slope_per_s: float = np.nan
    delta_percent: float = np.nan
    early_median: float = np.nan
    core_median: float = np.nan
    late_median: float = np.nan
    onset_strength: float = np.nan
    release_strength: float = np.nan
    plateau_score: float = np.nan
    monotonicity_rho: float = np.nan
    variability_percent: float = np.nan
    label: str = "undetermined"


@dataclass
class ResearchProfileResult:
    filename: str

    times_uniform: np.ndarray
    pitch_uniform_hz: np.ndarray
    reference_pitch_hz: np.ndarray
    centered_cents: np.ndarray
    vibrato_component_cents: np.ndarray
    extrema_idx: np.ndarray
    peaks_idx: np.ndarray
    troughs_idx: np.ndarray

    cycle_index: np.ndarray
    cycle_time_s: np.ndarray
    cycle_center_time_s: np.ndarray
    rate_hz: np.ndarray
    hoe_cents: np.ndarray
    rhe_cents: np.ndarray
    local_cv_rate_percent: np.ndarray
    local_cv_hoe_percent: np.ndarray
    local_cv_rhe_percent: np.ndarray
    steady_mask: np.ndarray

    full_mean_rate_hz: float = np.nan
    full_mean_hoe_cents: float = np.nan
    full_mean_rhe_cents: float = np.nan
    full_cv_rate_percent: float = np.nan
    full_cv_hoe_percent: float = np.nan
    full_cv_rhe_percent: float = np.nan

    steady_mean_rate_hz: float = np.nan
    steady_mean_hoe_cents: float = np.nan
    steady_mean_rhe_cents: float = np.nan
    steady_cv_rate_percent: float = np.nan
    steady_cv_hoe_percent: float = np.nan
    steady_cv_rhe_percent: float = np.nan

    full_vs_steady_rate_delta_percent: float = np.nan
    full_vs_steady_hoe_delta_percent: float = np.nan
    full_vs_steady_rhe_delta_percent: float = np.nan

    onset_candidate_time_s: float = np.nan
    steady_start_time_s: float = np.nan
    steady_end_time_s: float = np.nan
    release_candidate_time_s: float = np.nan
    onset_transition_duration_s: float = np.nan
    onset_transition_cycles: float = np.nan
    onset_rate_slope_hz_per_s: float = np.nan
    onset_hoe_slope_cents_per_s: float = np.nan
    onset_rhe_slope_cents_per_s: float = np.nan

    hoe_trend_label: str = "undetermined"
    rhe_trend_label: str = "undetermined"
    rate_trend_label: str = "undetermined"

    hoe_trend_summary: Optional[TrendDescriptorSummary] = None
    rhe_trend_summary: Optional[TrendDescriptorSummary] = None
    rate_trend_summary: Optional[TrendDescriptorSummary] = None

    profile_label: str = "undetermined"
    profile_reasoning: List[str] = field(default_factory=list)
    interpretation_lines: List[str] = field(default_factory=list)
    qc_flags: List[str] = field(default_factory=list)
    phases: List[ResearchPhase] = field(default_factory=list)


def _as_float_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _nan_interp_1d(x: np.ndarray) -> np.ndarray:
    x = _as_float_array(x).copy()
    if x.size == 0:
        return x
    valid = np.isfinite(x)
    if not np.any(valid):
        return x
    idx = np.arange(x.size)
    x[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
    return x


def _window_samples_from_ms(window_ms: float, fs: float, force_odd: bool = True, minimum: int = 3) -> int:
    n = int(round((float(window_ms) / 1000.0) * float(fs)))
    n = max(int(minimum), n)
    if force_odd and n % 2 == 0:
        n += 1
    return n


def _window_samples_from_s(window_s: float, fs: float, force_odd: bool = True, minimum: int = 3) -> int:
    n = int(round(float(window_s) * float(fs)))
    n = max(int(minimum), n)
    if force_odd and n % 2 == 0:
        n += 1
    return n


def _rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(_as_float_array(x))
    return s.rolling(window=window, center=True, min_periods=1).median().to_numpy(dtype=float)


def _safe_savgol(x: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    x = _as_float_array(x)
    if x.size < 3:
        return x.copy()

    if window_length <= polyorder:
        window_length = polyorder + 2
    if window_length % 2 == 0:
        window_length += 1
    if window_length > x.size:
        window_length = x.size if x.size % 2 == 1 else max(3, x.size - 1)
    if window_length <= polyorder or window_length < 3:
        return x.copy()

    nan_mask = ~np.isfinite(x)
    xf = _nan_interp_1d(x)
    try:
        y = savgol_filter(xf, window_length=window_length, polyorder=polyorder, mode="interp")
    except Exception:
        y = xf.copy()
    y[nan_mask] = np.nan
    return y


def _resample_to_uniform_time(
    times: np.ndarray,
    values: np.ndarray,
    new_sr: float,
    method: str = "linear",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
    x = _as_float_array(x)
    if x.size < 5:
        return x.copy()

    nan_mask = ~np.isfinite(x)
    xf = _nan_interp_1d(x)
    nyq = 0.5 * float(fs)

    try:
        if kind == "band":
            low, high = cutoff
            low = np.clip(float(low) / nyq, 1e-6, 0.999999)
            high = np.clip(float(high) / nyq, low + 1e-6, 0.999999)
            b, a = butter(int(order), [low, high], btype="band")
        elif kind == "low":
            wn = np.clip(float(cutoff) / nyq, 1e-6, 0.999999)
            b, a = butter(int(order), wn, btype="low")
        else:
            raise ValueError("kind must be 'band' or 'low'")

        padlen = 3 * (max(len(a), len(b)) - 1)
        if xf.size <= padlen:
            y = filtfilt(b, a, xf, method="gust")
        else:
            y = filtfilt(b, a, xf, padlen=padlen)
    except Exception:
        y = xf.copy()

    if preserve_nans:
        y[nan_mask] = np.nan
    return np.asarray(y, dtype=float)


def _safe_nanmean(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmean(x))


def _safe_nanmedian(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmedian(x))


def _safe_nanstd(x: np.ndarray, ddof: int = 1) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size < max(2, ddof + 1):
        return np.nan
    return float(np.nanstd(x, ddof=ddof))


def _cv_percent(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    mean_val = np.mean(x)
    if mean_val == 0:
        return np.nan
    return float(np.std(x, ddof=1) / mean_val * 100.0)


def _contiguous_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []

    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, mask.size - 1))
    return runs


def _normalize_time(x: np.ndarray) -> np.ndarray:
    x = _as_float_array(x)
    valid = np.isfinite(x)
    if np.sum(valid) < 2:
        return np.full_like(x, np.nan)
    xmin = np.nanmin(x[valid])
    xmax = np.nanmax(x[valid])
    out = np.full_like(x, np.nan)
    if xmax <= xmin:
        out[valid] = 0.0
    else:
        out[valid] = (x[valid] - xmin) / (xmax - xmin)
    return out


def hz_to_cents_relative_to_reference(pitch_hz: np.ndarray, ref_hz: np.ndarray) -> np.ndarray:
    pitch_hz = _as_float_array(pitch_hz)
    ref_hz = _as_float_array(ref_hz)
    if pitch_hz.size != ref_hz.size:
        raise ValueError("pitch_hz and ref_hz must have same length")

    out = np.full_like(pitch_hz, np.nan, dtype=float)
    valid = np.isfinite(pitch_hz) & np.isfinite(ref_hz) & (pitch_hz > 0) & (ref_hz > 0)
    out[valid] = 1200.0 * np.log2(pitch_hz[valid] / ref_hz[valid])
    return out


def estimate_reference_pitch_line(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    fs: float,
    reference_window_s: float,
    reference_savgol_ms: float,
    reference_savgol_polyorder: int,
    resample_method: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_uniform, f0_uniform = _resample_to_uniform_time(times, pitch_hz, new_sr=fs, method=resample_method)
    if t_uniform is None or f0_uniform is None:
        raise ValueError("Could not build a uniform pitch contour.")
    valid = np.isfinite(f0_uniform) & (f0_uniform > 0)
    if np.sum(valid) < 3:
        raise ValueError("Too few valid pitch values for analysis.")

    log2_f0 = np.full_like(f0_uniform, np.nan, dtype=float)
    log2_f0[valid] = np.log2(f0_uniform[valid])

    med_window = _window_samples_from_s(reference_window_s, fs=fs, force_odd=True, minimum=5)
    log2_ref = _rolling_nanmedian(log2_f0, med_window)

    sg_window = _window_samples_from_ms(reference_savgol_ms, fs=fs, force_odd=True, minimum=5)
    log2_ref = _safe_savgol(log2_ref, sg_window, int(reference_savgol_polyorder))

    ref_hz = np.full_like(log2_ref, np.nan, dtype=float)
    valid_ref = np.isfinite(log2_ref)
    ref_hz[valid_ref] = 2.0 ** log2_ref[valid_ref]

    return t_uniform, f0_uniform, ref_hz

def _merge_alternating_extrema(
    peaks_idx: np.ndarray,
    troughs_idx: np.ndarray,
    signal: np.ndarray,
) -> np.ndarray:
    """
    Merge peaks and troughs into a strictly alternating extrema sequence.

    If two adjacent detected extrema are of the same type, keep only the more
    extreme one (higher peak or lower trough).
    """
    tagged = [(int(i), 1) for i in peaks_idx] + [(int(i), -1) for i in troughs_idx]
    tagged.sort(key=lambda x: x[0])

    if not tagged:
        return np.array([], dtype=int)

    merged: List[Tuple[int, int]] = [tagged[0]]

    for idx, sign in tagged[1:]:
        last_idx, last_sign = merged[-1]

        if sign != last_sign:
            merged.append((idx, sign))
            continue

        last_val = signal[last_idx]
        curr_val = signal[idx]

        # Same type twice in a row: keep the more extreme one
        keep_current = (
            (sign == 1 and curr_val > last_val) or
            (sign == -1 and curr_val < last_val)
        )
        if keep_current:
            merged[-1] = (idx, sign)

    return np.asarray([idx for idx, _ in merged], dtype=int)

def _build_peak_trough_midline(
    t_uniform: np.ndarray,
    contour_cents: np.ndarray,
    peaks_idx: np.ndarray,
    troughs_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an intended middle line from separate peak and trough envelopes.

    upper_env(t) = interpolated envelope through detected peaks
    lower_env(t) = interpolated envelope through detected troughs
    midline(t)   = 0.5 * (upper_env(t) + lower_env(t))

    This makes rHE independent from the immediate peak-trough pair used for HoE.
    """
    peaks_idx = np.asarray(peaks_idx, dtype=int)
    troughs_idx = np.asarray(troughs_idx, dtype=int)

    if peaks_idx.size < 2 or troughs_idx.size < 2:
        raise ValueError("Too few peaks/troughs to build intended middle line.")

    peak_t = t_uniform[peaks_idx]
    peak_y = contour_cents[peaks_idx]

    trough_t = t_uniform[troughs_idx]
    trough_y = contour_cents[troughs_idx]

    valid_p = np.isfinite(peak_t) & np.isfinite(peak_y)
    valid_t = np.isfinite(trough_t) & np.isfinite(trough_y)

    peak_t = peak_t[valid_p]
    peak_y = peak_y[valid_p]
    trough_t = trough_t[valid_t]
    trough_y = trough_y[valid_t]

    if peak_t.size < 2 or trough_t.size < 2:
        raise ValueError("Too few valid peaks/troughs for intended middle line.")

    upper_interp = PchipInterpolator(peak_t, peak_y, extrapolate=True)
    lower_interp = PchipInterpolator(trough_t, trough_y, extrapolate=True)

    upper_env = np.asarray(upper_interp(t_uniform), dtype=float)
    lower_env = np.asarray(lower_interp(t_uniform), dtype=float)
    midline = 0.5 * (upper_env + lower_env)

    return upper_env, lower_env, midline

def _build_intended_midline_from_extrema(
    t_uniform: np.ndarray,
    contour_cents: np.ndarray,
    extrema_idx: np.ndarray,
    options: Dict[str, float | str | bool],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a slow intended middle line from successive-extrema midpoints.

    Important:
    - This is NOT a single global middle line.
    - It is also NOT the immediate midpoint of each current pair alone.
    - We first compute local midpoint values between adjacent extrema,
      then smooth those midpoint values across the note, and finally
      interpolate that slow curve back to the full time grid.

    This makes rHE analytically different from HoE.
    """
    extrema_idx = np.asarray(extrema_idx, dtype=int)

    if extrema_idx.size < 2:
        raise ValueError("Too few extrema to estimate intended middle line.")

    mid_times = []
    mid_vals = []

    for i1, i2 in zip(extrema_idx[:-1], extrema_idx[1:]):
        if i2 <= i1:
            continue

        c1 = contour_cents[i1]
        c2 = contour_cents[i2]
        t1 = t_uniform[i1]
        t2 = t_uniform[i2]

        if not (np.isfinite(c1) and np.isfinite(c2) and np.isfinite(t1) and np.isfinite(t2)):
            continue

        mid_times.append(0.5 * (t1 + t2))
        mid_vals.append(0.5 * (c1 + c2))

    mid_times = np.asarray(mid_times, dtype=float)
    mid_vals = np.asarray(mid_vals, dtype=float)

    valid = np.isfinite(mid_times) & np.isfinite(mid_vals)
    mid_times = mid_times[valid]
    mid_vals = mid_vals[valid]

    if mid_times.size < 2:
        raise ValueError("Too few valid midpoint estimates for intended middle line.")

    order = np.argsort(mid_times)
    mid_times = mid_times[order]
    mid_vals = mid_vals[order]

    keep = np.ones_like(mid_times, dtype=bool)
    keep[1:] = np.diff(mid_times) > 0
    mid_times = mid_times[keep]
    mid_vals = mid_vals[keep]

    if mid_times.size < 2:
        raise ValueError("Midpoint times are not usable for intended middle line.")

    mid_vals_smooth = _smooth_cycle_series(
        mid_vals,
        window_cycles=int(options["intended_midline_window_cycles"]),
        polyorder=int(options["intended_midline_polyorder"]),
    )

    interp_mid = interp1d(
        mid_times,
        mid_vals_smooth,
        kind="linear",
        bounds_error=False,
        fill_value=(float(mid_vals_smooth[0]), float(mid_vals_smooth[-1])),
    )

    intended_midline_uniform = np.asarray(interp_mid(t_uniform), dtype=float)

    return mid_times, mid_vals, mid_vals_smooth, intended_midline_uniform


def _prepare_cycle_domain_series(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> Dict[str, np.ndarray]:
    opts = dict(RESEARCH_PROFILE_DEFAULTS)
    if options:
        opts.update(options)

    fs = float(opts["resample_fs"])

    # ------------------------------------------------------------------
    # 1) Resample pitch to a uniform grid
    # ------------------------------------------------------------------
    t_uniform, pitch_uniform_hz = _resample_to_uniform_time(
        times,
        pitch_hz,
        new_sr=fs,
        method=str(opts["resample_method"]),
    )
    if t_uniform is None or pitch_uniform_hz is None:
        raise ValueError("Could not build a uniform pitch contour.")

    valid_pitch = np.isfinite(pitch_uniform_hz) & (pitch_uniform_hz > 0)
    if np.sum(valid_pitch) < 3:
        raise ValueError("Too few valid pitch values for analysis.")

    # ------------------------------------------------------------------
    # 2) Convert to cents using a fixed note reference
    # ------------------------------------------------------------------
    note_ref_hz = float(np.nanmedian(pitch_uniform_hz[valid_pitch]))
    if not np.isfinite(note_ref_hz) or note_ref_hz <= 0:
        raise ValueError("Could not determine a valid fixed reference pitch.")

    fixed_ref = np.full_like(pitch_uniform_hz, note_ref_hz, dtype=float)
    contour_cents = hz_to_cents_relative_to_reference(pitch_uniform_hz, fixed_ref)

    # ------------------------------------------------------------------
    # 3) Detect vibrato extrema from the band-passed contour
    # ------------------------------------------------------------------
    vibrato_component = _butter_filter(
        contour_cents,
        fs=fs,
        cutoff=(float(opts["bandpass_low_hz"]), float(opts["bandpass_high_hz"])),
        kind="band",
        order=int(opts["bandpass_order"]),
        preserve_nans=True,
    )

    sg_window = _window_samples_from_ms(
        float(opts["post_bandpass_savgol_ms"]),
        fs=fs,
        minimum=5,
    )
    vibrato_component = _safe_savgol(
        vibrato_component,
        sg_window,
        int(opts["post_bandpass_savgol_polyorder"]),
    )

    valid = np.isfinite(vibrato_component) & np.isfinite(contour_cents)
    t_valid = t_uniform[valid]
    vib_valid = vibrato_component[valid]

    if t_valid.size < 6:
        raise ValueError("Too few valid contour points for Profile analysis.")

    peaks_idx_valid, _ = find_peaks(
        vib_valid,
        prominence=float(opts["peak_prominence_cents"]),
        distance=int(opts["peak_distance_samples"]),
    )
    troughs_idx_valid, _ = find_peaks(
        -vib_valid,
        prominence=float(opts["peak_prominence_cents"]),
        distance=int(opts["peak_distance_samples"]),
    )

    extrema_idx_valid = _merge_alternating_extrema(
        peaks_idx_valid,
        troughs_idx_valid,
        vib_valid,
    )

    if extrema_idx_valid.size < 7:
        raise ValueError("Too few vibrato extrema were detected for Research Profile Analysis.")

    valid_to_full = np.where(valid)[0]
    peaks_idx = valid_to_full[peaks_idx_valid]
    troughs_idx = valid_to_full[troughs_idx_valid]
    extrema_idx = valid_to_full[extrema_idx_valid]

    # Refine extrema on the filtered detection contour, then evaluate the
    # unfiltered cents contour at those same times.
    peak_times_refined = np.asarray([
        refine_extremum_parabolic(t_valid, vib_valid, int(i), kind="peak")
        for i in peaks_idx_valid
    ], dtype=float)
    trough_times_refined = np.asarray([
        refine_extremum_parabolic(t_valid, vib_valid, int(i), kind="trough")
        for i in troughs_idx_valid
    ], dtype=float)
    peak_values_refined = np.asarray([
        interpolate_local_quadratic(t_uniform, contour_cents, int(i), tr)
        for i, tr in zip(peaks_idx, peak_times_refined)
    ], dtype=float)
    trough_values_refined = np.asarray([
        interpolate_local_quadratic(t_uniform, contour_cents, int(i), tr)
        for i, tr in zip(troughs_idx, trough_times_refined)
    ], dtype=float)

    peak_time_map = {int(i): float(t) for i, t in zip(peaks_idx_valid, peak_times_refined)}
    trough_time_map = {int(i): float(t) for i, t in zip(troughs_idx_valid, trough_times_refined)}
    peak_value_map = {int(i): float(v) for i, v in zip(peaks_idx_valid, peak_values_refined)}
    trough_value_map = {int(i): float(v) for i, v in zip(troughs_idx_valid, trough_values_refined)}

    extrema_times_refined = []
    extrema_values_refined = []
    for valid_idx in extrema_idx_valid:
        vi = int(valid_idx)
        if vi in peak_time_map:
            extrema_times_refined.append(peak_time_map[vi])
            extrema_values_refined.append(peak_value_map[vi])
        else:
            extrema_times_refined.append(trough_time_map.get(vi, float(t_valid[vi])))
            extrema_values_refined.append(
                trough_value_map.get(vi, float(contour_cents[valid_to_full[vi]]))
            )
    extrema_times_refined = np.asarray(extrema_times_refined, dtype=float)
    extrema_values_refined = np.asarray(extrema_values_refined, dtype=float)

    # ------------------------------------------------------------------
    # 4) Build an independent intended middle line from PEAK and TROUGH
    #    envelopes. This makes rHE independent from HoE.
    # ------------------------------------------------------------------
    if peaks_idx.size < 2 or troughs_idx.size < 2:
        raise ValueError("Too few peaks/troughs to build intended middle line.")

    peak_t = peak_times_refined
    peak_y = peak_values_refined
    trough_t = trough_times_refined
    trough_y = trough_values_refined

    valid_p = np.isfinite(peak_t) & np.isfinite(peak_y)
    valid_t = np.isfinite(trough_t) & np.isfinite(trough_y)

    peak_t = peak_t[valid_p]
    peak_y = peak_y[valid_p]
    trough_t = trough_t[valid_t]
    trough_y = trough_y[valid_t]

    if peak_t.size < 2 or trough_t.size < 2:
        raise ValueError("Too few valid peaks/troughs to build intended middle line.")

    upper_env_interp = PchipInterpolator(peak_t, peak_y, extrapolate=True)
    lower_env_interp = PchipInterpolator(trough_t, trough_y, extrapolate=True)

    upper_env_cents = np.asarray(upper_env_interp(t_uniform), dtype=float)
    lower_env_cents = np.asarray(lower_env_interp(t_uniform), dtype=float)

    intended_midline_cents_uniform = 0.5 * (upper_env_cents + lower_env_cents)

    # Smooth the middle line so it behaves as a slow intended line,
    # not as a cycle-by-cycle local midpoint.
    midline_window = _window_samples_from_ms(
        max(float(opts["reference_savgol_ms"]), 301.0),
        fs=fs,
        force_odd=True,
        minimum=7,
    )
    intended_midline_cents_uniform = _safe_savgol(
        intended_midline_cents_uniform,
        midline_window,
        2,
    )

    reference_pitch_hz = note_ref_hz * (2.0 ** (intended_midline_cents_uniform / 1200.0))

    # Contour relative to the intended middle line
    centered_cents = contour_cents - intended_midline_cents_uniform

    # ------------------------------------------------------------------
    # 5) Build cycle-domain series
    #    HoE = half peak-to-trough full extent
    #    rHE = average deviation of each extremum from the independent
    #          intended middle line
    # ------------------------------------------------------------------
    cycle_center_time_s = []
    cycle_time_s = []
    rate_hz = []
    hoe_cents = []
    rhe_cents = []
    cycle_start_idx = []
    cycle_end_idx = []

    for j in range(len(extrema_idx) - 1):
        i1 = int(extrema_idx[j])
        i2 = int(extrema_idx[j + 1])
        t1 = float(extrema_times_refined[j])
        t2 = float(extrema_times_refined[j + 1])

        dt = t2 - t1
        if not np.isfinite(dt) or dt <= 0:
            continue

        c1 = float(extrema_values_refined[j])
        c2 = float(extrema_values_refined[j + 1])
        m1 = float(np.interp(t1, t_uniform, intended_midline_cents_uniform))
        m2 = float(np.interp(t2, t_uniform, intended_midline_cents_uniform))

        if not (np.isfinite(c1) and np.isfinite(c2) and np.isfinite(m1) and np.isfinite(m2)):
            continue

        cycle_center_t = 0.5 * (t1 + t2)

        # 2.1.0: the rate of a half-cycle is the reciprocal of the complete
        # period(s) between same-kind extrema that contain it (mean of the
        # periods ending at t2 and starting at t1, where available). The
        # 2.0.x value 1 / (2 x half-cycle duration) is biased upward and its
        # CV inflated when rise and fall durations differ: for a periodic
        # contour with a 25 % rise fraction it gave 5.98 Hz (true 5.5) with
        # a CV of 28.9 %, and no steady core was found.
        periods = []
        if j >= 1:
            p_prev = t2 - float(extrema_times_refined[j - 1])
            if np.isfinite(p_prev) and p_prev > 0:
                periods.append(p_prev)
        if j + 2 < len(extrema_idx):
            p_next = float(extrema_times_refined[j + 2]) - t1
            if np.isfinite(p_next) and p_next > 0:
                periods.append(p_next)
        full_period = float(np.mean(periods)) if periods else 2.0 * dt

        hoe = 0.5 * abs(c2 - c1)
        rhe = 0.5 * (abs(c1 - m1) + abs(c2 - m2))

        cycle_center_time_s.append(cycle_center_t)
        cycle_time_s.append(dt)
        rate_hz.append(1.0 / full_period)
        hoe_cents.append(hoe)
        rhe_cents.append(rhe)
        cycle_start_idx.append(i1)
        cycle_end_idx.append(i2)

    cycle_center_time_s = np.asarray(cycle_center_time_s, dtype=float)
    cycle_time_s = np.asarray(cycle_time_s, dtype=float)
    rate_hz = np.asarray(rate_hz, dtype=float)
    hoe_cents = np.asarray(hoe_cents, dtype=float)
    rhe_cents = np.asarray(rhe_cents, dtype=float)
    cycle_index = np.arange(cycle_center_time_s.size, dtype=int)

    if cycle_center_time_s.size < int(opts["min_cycles_for_analysis"]):
        raise ValueError("Too few valid half-cycles for Research Profile Analysis.")

    return {
        "times_uniform": t_uniform,
        "pitch_uniform_hz": pitch_uniform_hz,
        "reference_pitch_hz": reference_pitch_hz,
        "centered_cents": centered_cents,
        "vibrato_component_cents": vibrato_component,
        "peaks_idx": peaks_idx,
        "troughs_idx": troughs_idx,
        "extrema_idx": extrema_idx,
        "cycle_index": cycle_index,
        "cycle_center_time_s": cycle_center_time_s,
        "cycle_time_s": cycle_time_s,
        "rate_hz": rate_hz,
        "hoe_cents": hoe_cents,
        "rhe_cents": rhe_cents,
        "cycle_start_idx": np.asarray(cycle_start_idx, dtype=int),
        "cycle_end_idx": np.asarray(cycle_end_idx, dtype=int),
        "note_reference_hz": note_ref_hz,
        "intended_midline_cents_uniform": intended_midline_cents_uniform,
        "intended_midline_cycle_times": t_uniform,
        "intended_midline_cycle_values": intended_midline_cents_uniform,
        "upper_env_cents": upper_env_cents,
        "lower_env_cents": lower_env_cents,
    }


def _rolling_cv(series: np.ndarray, window: int) -> np.ndarray:
    series = _as_float_array(series)
    out = np.full_like(series, np.nan, dtype=float)
    if series.size == 0:
        return out

    half = max(0, int(window) // 2)
    for i in range(series.size):
        s = max(0, i - half)
        e = min(series.size, i + half + 1)
        out[i] = _cv_percent(series[s:e])
    return out

def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_float_array(x)
    y = _as_float_array(y)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return np.nan

    xv = x[valid]
    yv = y[valid]

    xr = pd.Series(xv).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(yv).rank(method="average").to_numpy(dtype=float)

    if np.nanstd(xr) == 0 or np.nanstd(yr) == 0:
        return np.nan

    return float(np.corrcoef(xr, yr)[0, 1])


def _smooth_cycle_series(series: np.ndarray, window_cycles: int, polyorder: int) -> np.ndarray:
    y = _as_float_array(series)
    if y.size < 3:
        return y.copy()

    window = max(3, int(window_cycles))
    if window % 2 == 0:
        window += 1
    if window > y.size:
        window = y.size if y.size % 2 == 1 else max(3, y.size - 1)
    if window <= polyorder:
        return y.copy()

    return _safe_savgol(y, window, polyorder)


def _trim_edges(x: np.ndarray, y: np.ndarray, trim_cycles: int) -> Tuple[np.ndarray, np.ndarray]:
    x = _as_float_array(x)
    y = _as_float_array(y)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if x.size == 0:
        return x, y

    trim = max(0, int(trim_cycles))
    if x.size <= (2 * trim + 3):
        return x, y

    return x[trim:-trim], y[trim:-trim]


def _classify_trend_label(
    strong_slope: float,
    slope_per_s: float,
    onset_strength: float,
    release_strength: float,
    plateau_score: float,
    monotonicity_rho: float,
    variability_percent: float,
    options: Dict[str, float | str | bool],
) -> str:
    rise_drop_ratio = float(options["rise_drop_ratio"])
    mono_thr = float(options["monotonicity_threshold"])

    if plateau_score >= 0.80 and onset_strength >= rise_drop_ratio and release_strength >= rise_drop_ratio:
        return "rise_plateau_fall"

    if plateau_score >= 0.80 and onset_strength >= rise_drop_ratio and release_strength < rise_drop_ratio:
        return "rising_to_plateau"

    if plateau_score >= 0.80 and onset_strength < rise_drop_ratio and release_strength >= rise_drop_ratio:
        return "steady_to_release"

    # 2.1.0: a consistent, strong monotonic change is tested before the
    # plateau rule, because a moderate ramp stays within the plateau
    # tolerance around its own median.
    if np.isfinite(monotonicity_rho) and np.isfinite(slope_per_s):
        if monotonicity_rho >= mono_thr and slope_per_s >= strong_slope:
            return "monotonic_increase"
        if monotonicity_rho <= -mono_thr and slope_per_s <= -strong_slope:
            return "monotonic_decrease"

    if plateau_score >= 0.85 and onset_strength < rise_drop_ratio and release_strength < rise_drop_ratio:
        return "steady_plateau"

    if np.isfinite(variability_percent) and variability_percent >= 18.0:
        return "variable_or_fragmented"

    return "mixed_trend"


def _build_trend_descriptor(
    cycle_center_time_s: np.ndarray,
    series: np.ndarray,
    target_name: str,
    steady_run: Optional[Tuple[int, int]],
    options: Dict[str, float | str | bool],
) -> TrendDescriptorSummary:
    t = _as_float_array(cycle_center_time_s)
    y = _as_float_array(series)

    sm = _smooth_cycle_series(
        y,
        window_cycles=int(options["trend_savgol_window_cycles"]),
        polyorder=int(options["trend_savgol_polyorder"]),
    )

    tt, yy = _trim_edges(t, sm, int(options["trend_trim_cycles"]))

    if tt.size < 3:
        return TrendDescriptorSummary(
            target_name=target_name,
            n_points=int(np.sum(np.isfinite(y))),
            trimmed_n_points=int(tt.size),
            label="insufficient_data",
        )

    early_n = max(3, int(np.ceil(tt.size * 0.20)))
    late_n = max(3, int(np.ceil(tt.size * 0.20)))

    early_median = _safe_nanmedian(yy[:early_n])
    late_median = _safe_nanmedian(yy[-late_n:])

    if steady_run is not None:
        s0, s1 = steady_run
        core_slice = sm[s0:s1 + 1]
    else:
        mid0 = int(np.floor(tt.size * 0.30))
        mid1 = int(np.ceil(tt.size * 0.70))
        core_slice = yy[mid0:mid1]

    core_median = _safe_nanmedian(core_slice)
    if not np.isfinite(core_median):
        core_median = _safe_nanmedian(yy)

    denom = max(abs(core_median), 1e-9)
    onset_strength = max(0.0, float((core_median - early_median) / denom)) if np.isfinite(early_median) else np.nan
    release_strength = max(0.0, float((core_median - late_median) / denom)) if np.isfinite(late_median) else np.nan

    # 2.1.0: absolute floors in the unit of the series. 2.0.x used a floor of
    # 3.0 and a strong-slope threshold of 6.0 per second for every series,
    # values meant for cents; for rate (Hz) they made every rate trend a
    # plateau and a rise from 5 to 7 Hz was labelled steady.
    is_rate = str(target_name).strip().lower().startswith("rate")
    tol_floor = float(options.get("plateau_tol_floor_rate_hz", 0.2)) if is_rate else 3.0
    tol = max(tol_floor, float(options["plateau_tol_ratio"]) * abs(core_median))
    if np.sum(np.isfinite(core_slice)) > 0:
        plateau_score = float(np.mean(np.abs(core_slice - core_median) <= tol))
    else:
        plateau_score = np.nan

    variability_percent = _cv_percent(core_slice)

    t0 = tt - tt[0]
    if np.sum(np.isfinite(t0) & np.isfinite(yy)) >= 2 and np.nanmax(t0) > np.nanmin(t0):
        try:
            coeffs = np.polyfit(t0, yy, 1)
            slope_per_s = float(coeffs[0])
        except Exception:
            slope_per_s = np.nan
    else:
        slope_per_s = np.nan

    monotonicity_rho = _safe_spearman(tt, yy)

    if np.isfinite(early_median) and np.isfinite(late_median):
        delta_percent = float((late_median - early_median) / max(abs(core_median), 1e-9) * 100.0)
    else:
        delta_percent = np.nan

    strong_slope = (float(options.get("strong_slope_rate_hz_per_s", 0.25)) if is_rate
                    else float(options["strong_slope_cents_per_s"]))
    label = _classify_trend_label(
        strong_slope=strong_slope,
        slope_per_s=slope_per_s,
        onset_strength=onset_strength,
        release_strength=release_strength,
        plateau_score=plateau_score,
        monotonicity_rho=monotonicity_rho,
        variability_percent=variability_percent,
        options=options,
    )

    return TrendDescriptorSummary(
        target_name=target_name,
        n_points=int(np.sum(np.isfinite(y))),
        trimmed_n_points=int(tt.size),
        slope_per_s=slope_per_s,
        delta_percent=delta_percent,
        early_median=early_median,
        core_median=core_median,
        late_median=late_median,
        onset_strength=onset_strength,
        release_strength=release_strength,
        plateau_score=plateau_score,
        monotonicity_rho=monotonicity_rho,
        variability_percent=variability_percent,
        label=label,
    )


def _find_steady_run(
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
    options: Dict[str, float | str | bool],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
    window_cycles = max(3, int(options["steady_window_cycles"]))

    local_cv_rate = _rolling_cv(rate_hz, window_cycles)
    # 2.1.0: under a linear pitch drift the HoE of rising and falling
    # half-cycles alternates (e.g. 41/59 cents for a 50-cent vibrato with a
    # 200 cents/s drift), which gave a local CV near 20 % and no steady core
    # for a perfectly steady vibrato. The steadiness test uses the mean of
    # adjacent half-cycles, which cancels a linear drift.
    hoe_arr = _as_float_array(hoe_cents)
    hoe_pair = hoe_arr.copy()
    if hoe_arr.size >= 2:
        hoe_pair[:-1] = 0.5 * (hoe_arr[:-1] + hoe_arr[1:])
        hoe_pair[-1] = hoe_pair[-2]
    local_cv_hoe = _rolling_cv(hoe_pair, window_cycles)
    local_cv_rhe = _rolling_cv(rhe_cents, window_cycles)

    median_hoe = _safe_nanmedian(hoe_cents)
    activity_mask = np.isfinite(hoe_cents) & (
        hoe_cents >= max(
            float(options["weak_vibrato_threshold_cents"]),
            0.45 * median_hoe if np.isfinite(median_hoe) else 0.0,
        )
    )

    steady_mask = (
        np.isfinite(local_cv_rate)
        & np.isfinite(local_cv_hoe)
        & np.isfinite(local_cv_rhe)
        & activity_mask
        & (local_cv_rate <= float(options["steady_max_cv_rate_percent"]))
        & (local_cv_hoe <= float(options["steady_max_cv_hoe_percent"]))
        & (local_cv_rhe <= float(options["steady_max_cv_rhe_percent"]))
    )

    min_cycles = max(2, int(options["steady_min_cycles"]))
    run = None
    runs = _contiguous_true_runs(steady_mask)
    if runs:
        valid_runs = [(s, e) for s, e in runs if (e - s + 1) >= min_cycles]
        if valid_runs:
            lengths = [e - s + 1 for s, e in valid_runs]
            run = valid_runs[int(np.argmax(lengths))]
        else:
            lengths = [e - s + 1 for s, e in runs]
            run = runs[int(np.argmax(lengths))]

    return local_cv_rate, local_cv_hoe, local_cv_rhe, steady_mask, run


def _summarize_phase(
    name: str,
    start: int,
    end: int,
    cycle_center_time_s: np.ndarray,
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
) -> ResearchPhase:
    idx = slice(start, end + 1)
    return ResearchPhase(
        name=name,
        start_idx=start,
        end_idx=end,
        start_time_s=float(cycle_center_time_s[start]),
        end_time_s=float(cycle_center_time_s[end]),
        duration_s=float(cycle_center_time_s[end] - cycle_center_time_s[start]),
        n_cycles=int(end - start + 1),
        mean_rate_hz=_safe_nanmean(rate_hz[idx]),
        mean_hoe_cents=_safe_nanmean(hoe_cents[idx]),
        mean_rhe_cents=_safe_nanmean(rhe_cents[idx]),
        cv_rate_percent=_cv_percent(rate_hz[idx]),
        cv_hoe_percent=_cv_percent(hoe_cents[idx]),
        cv_rhe_percent=_cv_percent(rhe_cents[idx]),
    )


def _build_phase_summaries(
    cycle_center_time_s: np.ndarray,
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
    steady_run: Optional[Tuple[int, int]],
    onset_idx: Optional[int],
    release_idx: Optional[int],
) -> List[ResearchPhase]:
    n = cycle_center_time_s.size
    phases: List[ResearchPhase] = []

    if n == 0:
        return phases

    if steady_run is None:
        phases.append(_summarize_phase("full_excerpt", 0, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))
        return phases

    s0, s1 = steady_run

    if onset_idx is not None and onset_idx < s0:
        phases.append(_summarize_phase("onset_transition", onset_idx, s0 - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))
    elif s0 > 0:
        phases.append(_summarize_phase("pre_steady", 0, s0 - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))

    phases.append(_summarize_phase("steady_core", s0, s1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))

    if release_idx is not None and release_idx > s1:
        phases.append(_summarize_phase("release_transition", release_idx, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))
    elif s1 < n - 1:
        phases.append(_summarize_phase("post_steady", s1 + 1, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents))

    return phases


def _detect_onset_release_candidates(
    cycle_center_time_s: np.ndarray,
    hoe_cents: np.ndarray,
    steady_run: Optional[Tuple[int, int]],
    options: Dict[str, float | str | bool],
) -> Tuple[Optional[int], Optional[int], List[str]]:
    qc_flags: List[str] = []

    if cycle_center_time_s.size == 0:
        return None, None, ["empty_cycle_series"]

    sm = _smooth_cycle_series(
        hoe_cents,
        window_cycles=int(options["trend_savgol_window_cycles"]),
        polyorder=int(options["trend_savgol_polyorder"]),
    )

    if steady_run is None:
        median_hoe = _safe_nanmedian(hoe_cents)
        if not np.isfinite(median_hoe):
            return None, None, ["invalid_extent_series"]

        active_threshold = max(
            float(options["weak_vibrato_threshold_cents"]),
            float(options["onset_activity_ratio"]) * median_hoe,
        )
        active_mask = np.isfinite(sm) & (sm >= active_threshold)
        runs = _contiguous_true_runs(active_mask)

        onset_idx = int(runs[0][0]) if runs else None
        release_idx = None
        return onset_idx, release_idx, qc_flags

    s0, s1 = steady_run
    steady_med = _safe_nanmedian(sm[s0:s1 + 1])
    if not np.isfinite(steady_med):
        return None, None, ["invalid_steady_core"]

    tol = max(3.0, float(options["plateau_tol_ratio"]) * abs(steady_med))

    onset_idx = None
    if s0 > 0:
        for i in range(s0 - 1, -1, -1):
            if np.isfinite(sm[i]) and sm[i] < (steady_med - tol):
                onset_idx = i
                break
        if onset_idx is None:
            onset_idx = 0

    release_idx = None
    if s1 < len(sm) - 1:
        for i in range(s1 + 1, len(sm)):
            if np.isfinite(sm[i]) and sm[i] < (steady_med - tol):
                release_idx = i
                break

    guard_cycles = max(1, int(options["edge_guard_cycles"]))
    if onset_idx is not None and onset_idx <= guard_cycles:
        qc_flags.append("cropped_left_possible")
    if release_idx is not None and release_idx >= cycle_center_time_s.size - 1 - guard_cycles:
        qc_flags.append("cropped_right_possible")

    return onset_idx, release_idx, qc_flags


def _compute_onset_metrics(
    cycle_center_time_s: np.ndarray,
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
    onset_idx: Optional[int],
    steady_run: Optional[Tuple[int, int]],
) -> Dict[str, float]:
    metrics = {
        "onset_candidate_time_s": np.nan,
        "steady_start_time_s": np.nan,
        "steady_end_time_s": np.nan,
        "release_candidate_time_s": np.nan,
        "onset_transition_duration_s": np.nan,
        "onset_transition_cycles": np.nan,
        "onset_rate_slope_hz_per_s": np.nan,
        "onset_hoe_slope_cents_per_s": np.nan,
        "onset_rhe_slope_cents_per_s": np.nan,
    }

    if cycle_center_time_s.size == 0:
        return metrics

    if steady_run is not None:
        metrics["steady_start_time_s"] = float(cycle_center_time_s[steady_run[0]])
        metrics["steady_end_time_s"] = float(cycle_center_time_s[steady_run[1]])

    if onset_idx is None or steady_run is None:
        return metrics

    s0, _ = steady_run
    if onset_idx >= s0:
        return metrics

    metrics["onset_candidate_time_s"] = float(cycle_center_time_s[onset_idx])
    metrics["onset_transition_duration_s"] = float(cycle_center_time_s[s0] - cycle_center_time_s[onset_idx])
    metrics["onset_transition_cycles"] = float(s0 - onset_idx)

    x = cycle_center_time_s[onset_idx:s0 + 1]
    x0 = x - x[0]

    for key, series in [
        ("onset_rate_slope_hz_per_s", rate_hz[onset_idx:s0 + 1]),
        ("onset_hoe_slope_cents_per_s", hoe_cents[onset_idx:s0 + 1]),
        ("onset_rhe_slope_cents_per_s", rhe_cents[onset_idx:s0 + 1]),
    ]:
        valid = np.isfinite(x0) & np.isfinite(series)
        if np.sum(valid) >= 2 and np.nanmax(x0[valid]) > np.nanmin(x0[valid]):
            try:
                coeffs = np.polyfit(x0[valid], series[valid], 1)
                metrics[key] = float(coeffs[0])
            except Exception:
                pass

    return metrics


def _assign_Profile(
    steady_run: Optional[Tuple[int, int]],
    onset_idx: Optional[int],
    release_idx: Optional[int],
    hoe_summary: TrendDescriptorSummary,
    rhe_summary: TrendDescriptorSummary,
    rate_summary: TrendDescriptorSummary,
    full_cv_hoe_percent: float,
    full_cv_rate_percent: float,
    qc_flags: List[str],
) -> Tuple[str, List[str], List[str]]:
    reasoning: List[str] = []
    interpretation: List[str] = []

    if "too_few_cycles" in qc_flags:
        return (
            "uncertain_short_excerpt",
            ["Too few cycles were available for a stable Profile decision."],
            ["Treat this note cautiously because the sample is too short."],
        )

    fragmented = False
    if np.isfinite(full_cv_hoe_percent) and full_cv_hoe_percent >= 20.0:
        fragmented = True
    if np.isfinite(full_cv_rate_percent) and full_cv_rate_percent >= 12.0:
        fragmented = True
    if "fragmented_behavior" in qc_flags:
        fragmented = True

    if fragmented and steady_run is None:
        reasoning.append("No clear steady core was found and variability is high.")
        interpretation.append("The note behaves like a fragmented or multi-phase vibrato sample.")
        return "fragmented_multiphase", reasoning, interpretation

    label = hoe_summary.label

    if label == "rise_plateau_fall":
        reasoning.append("HoE shows a clear rise, stable plateau, and later weakening.")
        interpretation.append("The note behaves like a rise-plateau-fall vibrato pattern.")
        return label, reasoning, interpretation

    if label == "rising_to_plateau":
        reasoning.append("HoE rises from the beginning and then stabilizes.")
        interpretation.append("The note behaves like a rising-to-plateau vibrato pattern.")
        return label, reasoning, interpretation

    if label == "steady_to_release":
        reasoning.append("HoE is stable first and weakens toward the end.")
        interpretation.append("The note behaves like a steady-to-release vibrato pattern.")
        return label, reasoning, interpretation

    if label == "steady_plateau":
        reasoning.append("HoE remains close to a stable central level for most of the note.")
        interpretation.append("The note behaves like a steady plateau excerpt.")
        return "steady_plateau_excerpt", reasoning, interpretation

    if label == "monotonic_increase":
        reasoning.append("HoE shows a sustained upward trend without a clear plateau.")
        interpretation.append("The note behaves like a monotonic increase pattern.")
        return label, reasoning, interpretation

    if label == "monotonic_decrease":
        reasoning.append("HoE shows a sustained downward trend without a clear plateau.")
        interpretation.append("The note behaves like a monotonic decrease pattern.")
        return label, reasoning, interpretation

    if fragmented:
        reasoning.append("Variability is high and the note departs from a single stable pattern.")
        interpretation.append("The note behaves like a variable or fragmented vibrato sample.")
        return "fragmented_multiphase", reasoning, interpretation

    reasoning.append("The HoE trajectory does not support a single clear Profile.")
    interpretation.append("The note is best described as a mixed or uncertain vibrato Profile.")
    return "uncertain_Profile", reasoning, interpretation


def analyze_research_profile(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    filename: str = "",
    options: Optional[Dict[str, float | str | bool]] = None,
) -> ResearchProfileResult:
    opts = dict(RESEARCH_PROFILE_DEFAULTS)
    if options:
        opts.update(options)

    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)
    qc_flags: List[str] = []

    valid_pitch = np.isfinite(pitch_hz) & (pitch_hz > 0)
    if np.sum(valid_pitch) < 6:
        raise ValueError("Too few valid pitch points for Research Profile Analysis.")

    duration_s = float(np.nanmax(times[valid_pitch]) - np.nanmin(times[valid_pitch])) if np.sum(valid_pitch) >= 2 else np.nan
    if np.isfinite(duration_s) and duration_s < float(opts["min_note_duration_s"]):
        qc_flags.append("too_short_note")

    prepared = _prepare_cycle_domain_series(times, pitch_hz, options=opts)
    cycle_center_time_s = prepared["cycle_center_time_s"]
    cycle_time_s = prepared["cycle_time_s"]
    rate_hz = prepared["rate_hz"]
    hoe_cents = prepared["hoe_cents"]
    rhe_cents = prepared["rhe_cents"]

    if cycle_center_time_s.size < int(opts["min_cycles_for_analysis"]):
        qc_flags.append("too_few_cycles")
    if np.isfinite(_safe_nanmedian(hoe_cents)) and _safe_nanmedian(hoe_cents) < float(opts["weak_vibrato_threshold_cents"]):
        qc_flags.append("weak_vibrato")

    local_cv_rate, local_cv_hoe, local_cv_rhe, steady_mask, steady_run = _find_steady_run(rate_hz, hoe_cents, rhe_cents, opts)
    if steady_run is None:
        qc_flags.append("no_steady_core")
    else:
        stable_runs = _contiguous_true_runs(steady_mask)
        if len(stable_runs) > 1:
            qc_flags.append("fragmented_behavior")

    onset_idx, release_idx, crop_flags = _detect_onset_release_candidates(cycle_center_time_s, hoe_cents, steady_run, opts)
    qc_flags.extend(crop_flags)

    onset_metrics = _compute_onset_metrics(
        cycle_center_time_s,
        rate_hz,
        hoe_cents,
        rhe_cents,
        onset_idx,
        steady_run,
    )
    if release_idx is not None:
        onset_metrics["release_candidate_time_s"] = float(cycle_center_time_s[release_idx])

    hoe_summary = _build_trend_descriptor(
        cycle_center_time_s,
        hoe_cents,
        "HoE",
        steady_run=steady_run,
        options=opts,
    )
    rhe_summary = _build_trend_descriptor(
        cycle_center_time_s,
        rhe_cents,
        "rHE",
        steady_run=steady_run,
        options=opts,
    )
    rate_summary = _build_trend_descriptor(
        cycle_center_time_s,
        rate_hz,
        "Rate",
        steady_run=steady_run,
        options=opts,
    )

    if hoe_summary.label == "insufficient_data":
        qc_flags.append("poor_trend_description_hoe")
    if rhe_summary.label == "insufficient_data":
        qc_flags.append("poor_trend_description_rhe")
    if rate_summary.label == "insufficient_data":
        qc_flags.append("poor_trend_description_rate")

    full_mean_rate_hz = _safe_nanmean(rate_hz)
    full_mean_hoe_cents = _safe_nanmean(hoe_cents)
    full_mean_rhe_cents = _safe_nanmean(rhe_cents)
    full_cv_rate_percent = _cv_percent(rate_hz)
    full_cv_hoe_percent = _cv_percent(hoe_cents)
    full_cv_rhe_percent = _cv_percent(rhe_cents)

    if steady_run is not None:
        s0, s1 = steady_run
        steady_rate = rate_hz[s0:s1 + 1]
        steady_hoe = hoe_cents[s0:s1 + 1]
        steady_rhe = rhe_cents[s0:s1 + 1]
    else:
        steady_rate = np.array([], dtype=float)
        steady_hoe = np.array([], dtype=float)
        steady_rhe = np.array([], dtype=float)

    steady_mean_rate_hz = _safe_nanmean(steady_rate)
    steady_mean_hoe_cents = _safe_nanmean(steady_hoe)
    steady_mean_rhe_cents = _safe_nanmean(steady_rhe)
    steady_cv_rate_percent = _cv_percent(steady_rate)
    steady_cv_hoe_percent = _cv_percent(steady_hoe)
    steady_cv_rhe_percent = _cv_percent(steady_rhe)

    def delta_percent(full_val: float, steady_val: float) -> float:
        if not (np.isfinite(full_val) and np.isfinite(steady_val)):
            return np.nan
        if full_val == 0:
            return np.nan
        return float((steady_val - full_val) / abs(full_val) * 100.0)

    full_vs_steady_rate_delta_percent = delta_percent(full_mean_rate_hz, steady_mean_rate_hz)
    full_vs_steady_hoe_delta_percent = delta_percent(full_mean_hoe_cents, steady_mean_hoe_cents)
    full_vs_steady_rhe_delta_percent = delta_percent(full_mean_rhe_cents, steady_mean_rhe_cents)

    phases = _build_phase_summaries(
        cycle_center_time_s,
        rate_hz,
        hoe_cents,
        rhe_cents,
        steady_run,
        onset_idx,
        release_idx,
    )

    profile_label, profile_reasoning, interpretation_lines = _assign_Profile(
        steady_run=steady_run,
        onset_idx=onset_idx,
        release_idx=release_idx,
        hoe_summary=hoe_summary,
        rhe_summary=rhe_summary,
        rate_summary=rate_summary,
        full_cv_hoe_percent=full_cv_hoe_percent,
        full_cv_rate_percent=full_cv_rate_percent,
        qc_flags=qc_flags,
    )

    if np.isfinite(full_vs_steady_hoe_delta_percent):
        if full_vs_steady_hoe_delta_percent > 10.0:
            interpretation_lines.append("The steady core is noticeably wider than the full-note average.")
        elif full_vs_steady_hoe_delta_percent < -10.0:
            interpretation_lines.append("The full note contains wider fluctuations outside the steady core.")

    if np.isfinite(full_vs_steady_rate_delta_percent):
        if abs(full_vs_steady_rate_delta_percent) <= 5.0:
            interpretation_lines.append("Mean vibrato rate is similar in the full note and the steady core.")
        else:
            interpretation_lines.append("Mean vibrato rate differs between the full note and the steady core.")

    seen = set()
    qc_flags = [flag for flag in qc_flags if not (flag in seen or seen.add(flag))]

    return ResearchProfileResult(
        filename=os.path.basename(filename) if filename else "",
        times_uniform=prepared["times_uniform"],
        pitch_uniform_hz=prepared["pitch_uniform_hz"],
        reference_pitch_hz=prepared["reference_pitch_hz"],
        centered_cents=prepared["centered_cents"],
        vibrato_component_cents=prepared["vibrato_component_cents"],
        extrema_idx=prepared["extrema_idx"],
        peaks_idx=prepared["peaks_idx"],
        troughs_idx=prepared["troughs_idx"],
        cycle_index=prepared["cycle_index"],
        cycle_time_s=cycle_time_s,
        cycle_center_time_s=cycle_center_time_s,
        rate_hz=rate_hz,
        hoe_cents=hoe_cents,
        rhe_cents=rhe_cents,
        local_cv_rate_percent=local_cv_rate,
        local_cv_hoe_percent=local_cv_hoe,
        local_cv_rhe_percent=local_cv_rhe,
        steady_mask=steady_mask,
        full_mean_rate_hz=full_mean_rate_hz,
        full_mean_hoe_cents=full_mean_hoe_cents,
        full_mean_rhe_cents=full_mean_rhe_cents,
        full_cv_rate_percent=full_cv_rate_percent,
        full_cv_hoe_percent=full_cv_hoe_percent,
        full_cv_rhe_percent=full_cv_rhe_percent,
        steady_mean_rate_hz=steady_mean_rate_hz,
        steady_mean_hoe_cents=steady_mean_hoe_cents,
        steady_mean_rhe_cents=steady_mean_rhe_cents,
        steady_cv_rate_percent=steady_cv_rate_percent,
        steady_cv_hoe_percent=steady_cv_hoe_percent,
        steady_cv_rhe_percent=steady_cv_rhe_percent,
        full_vs_steady_rate_delta_percent=full_vs_steady_rate_delta_percent,
        full_vs_steady_hoe_delta_percent=full_vs_steady_hoe_delta_percent,
        full_vs_steady_rhe_delta_percent=full_vs_steady_rhe_delta_percent,
        onset_candidate_time_s=onset_metrics["onset_candidate_time_s"],
        steady_start_time_s=onset_metrics["steady_start_time_s"],
        steady_end_time_s=onset_metrics["steady_end_time_s"],
        release_candidate_time_s=onset_metrics["release_candidate_time_s"],
        onset_transition_duration_s=onset_metrics["onset_transition_duration_s"],
        onset_transition_cycles=onset_metrics["onset_transition_cycles"],
        onset_rate_slope_hz_per_s=onset_metrics["onset_rate_slope_hz_per_s"],
        onset_hoe_slope_cents_per_s=onset_metrics["onset_hoe_slope_cents_per_s"],
        onset_rhe_slope_cents_per_s=onset_metrics["onset_rhe_slope_cents_per_s"],
        hoe_trend_label=hoe_summary.label,
        rhe_trend_label=rhe_summary.label,
        rate_trend_label=rate_summary.label,
        hoe_trend_summary=hoe_summary,
        rhe_trend_summary=rhe_summary,
        rate_trend_summary=rate_summary,
        profile_label=profile_label,
        profile_reasoning=profile_reasoning,
        interpretation_lines=interpretation_lines,
        qc_flags=qc_flags,
        phases=phases,
    )

def _primary_research_trend_descriptor(result: ResearchProfileResult) -> Tuple[str, str]:
    """
    Return the primary descriptive trend descriptor used for the research
    Profile summary.

    This is intentionally NOT a model-selection result.
    It does not use AIC, BIC, 4PL, logistic fitting, or parametric model ranking.

    The primary descriptor is HoE-based because HoE is the main research
    half-extent descriptor used for Profile labeling in this module.
    """
    hoe_label = str(getattr(result, "hoe_trend_label", "") or "").strip()

    if hoe_label:
        return hoe_label, "HoE_descriptive_trend"

    rhe_label = str(getattr(result, "rhe_trend_label", "") or "").strip()
    if rhe_label:
        return rhe_label, "rHE_descriptive_trend"

    rate_label = str(getattr(result, "rate_trend_label", "") or "").strip()
    if rate_label:
        return rate_label, "rate_descriptive_trend"

    return "undetermined", "not_available"


def research_result_to_dict(result: ResearchProfileResult) -> Dict[str, float | str | bool]:
    primary_trend_descriptor, primary_trend_source = _primary_research_trend_descriptor(result)

    return {
        "Research_File": result.filename,
        "Research_Mode": "research_Profile",
        "Research_ProfileLabel": result.profile_label,

        "Research_HoE_Definition": RESEARCH_HOE_DESCRIPTION,
        "Research_rHE_Definition": RESEARCH_RHE_DESCRIPTION,

        # Descriptive trend descriptor names.
        # These replace misleading "model" wording.
        "Research_PrimaryTrendDescriptor": primary_trend_descriptor,
        "Research_PrimaryTrendSource": primary_trend_source,
        "Research_TrendDescriptorBasis": "descriptive_rule_based_trend_no_AIC_BIC_4PL",

        # GUI-friendly aliases
        "Research_HoETrendLabel": result.hoe_trend_label,
        "Research_rHETrendLabel": result.rhe_trend_label,
        "Research_RateTrendLabel": result.rate_trend_label,

        "Research_FullMeanRate_Hz": result.full_mean_rate_hz,
        "Research_FullMeanHoE_cents": result.full_mean_hoe_cents,
        "Research_FullMeanRHE_cents": result.full_mean_rhe_cents,

        # Clearer aliases
        "Research_FullMeanHoE_ResearchHalfExtent_cents": result.full_mean_hoe_cents,
        "Research_FullMeanrHE_RelativeResearchHalfExtent_cents": result.full_mean_rhe_cents,

        "Research_FullCVRate_%": result.full_cv_rate_percent,
        "Research_FullCVHoE_%": result.full_cv_hoe_percent,
        "Research_FullCVRHE_%": result.full_cv_rhe_percent,

        # Clearer aliases
        "Research_FullCVHoE_ResearchHalfExtent_%": result.full_cv_hoe_percent,
        "Research_FullCVrHE_RelativeResearchHalfExtent_%": result.full_cv_rhe_percent,

        "Research_SteadyMeanRate_Hz": result.steady_mean_rate_hz,
        "Research_SteadyMeanHoE_cents": result.steady_mean_hoe_cents,
        "Research_SteadyMeanRHE_cents": result.steady_mean_rhe_cents,

        # Clearer aliases
        "Research_SteadyMeanHoE_ResearchHalfExtent_cents": result.steady_mean_hoe_cents,
        "Research_SteadyMeanrHE_RelativeResearchHalfExtent_cents": result.steady_mean_rhe_cents,

        "Research_SteadyCVRate_%": result.steady_cv_rate_percent,
        "Research_SteadyCVHoE_%": result.steady_cv_hoe_percent,
        "Research_SteadyCVRHE_%": result.steady_cv_rhe_percent,

        # Clearer aliases
        "Research_SteadyCVHoE_ResearchHalfExtent_%": result.steady_cv_hoe_percent,
        "Research_SteadyCVrHE_RelativeResearchHalfExtent_%": result.steady_cv_rhe_percent,

        "Research_FullVsSteadyRateDelta_%": result.full_vs_steady_rate_delta_percent,
        "Research_FullVsSteadyHoEDelta_%": result.full_vs_steady_hoe_delta_percent,
        "Research_FullVsSteadyRHEDelta_%": result.full_vs_steady_rhe_delta_percent,

        "Research_OnsetCandidate_s": result.onset_candidate_time_s,
        "Research_SteadyStart_s": result.steady_start_time_s,
        "Research_SteadyEnd_s": result.steady_end_time_s,
        "Research_ReleaseCandidate_s": result.release_candidate_time_s,
        "Research_OnsetTransitionDuration_s": result.onset_transition_duration_s,
        "Research_OnsetTransitionCycles": result.onset_transition_cycles,
        "Research_OnsetRateSlope_Hz_per_s": result.onset_rate_slope_hz_per_s,
        "Research_OnsetHoESlope_cents_per_s": result.onset_hoe_slope_cents_per_s,
        "Research_OnsetRHESlope_cents_per_s": result.onset_rhe_slope_cents_per_s,

        "Research_HoE_Slope_cents_per_s": result.hoe_trend_summary.slope_per_s if result.hoe_trend_summary else np.nan,
        "Research_HoE_OnsetStrength": result.hoe_trend_summary.onset_strength if result.hoe_trend_summary else np.nan,
        "Research_HoE_ReleaseStrength": result.hoe_trend_summary.release_strength if result.hoe_trend_summary else np.nan,
        "Research_HoE_PlateauScore": result.hoe_trend_summary.plateau_score if result.hoe_trend_summary else np.nan,
        "Research_HoE_MonotonicityRho": result.hoe_trend_summary.monotonicity_rho if result.hoe_trend_summary else np.nan,

        "Research_rHE_Slope_cents_per_s": result.rhe_trend_summary.slope_per_s if result.rhe_trend_summary else np.nan,
        "Research_rHE_OnsetStrength": result.rhe_trend_summary.onset_strength if result.rhe_trend_summary else np.nan,
        "Research_rHE_ReleaseStrength": result.rhe_trend_summary.release_strength if result.rhe_trend_summary else np.nan,
        "Research_rHE_PlateauScore": result.rhe_trend_summary.plateau_score if result.rhe_trend_summary else np.nan,
        "Research_rHE_MonotonicityRho": result.rhe_trend_summary.monotonicity_rho if result.rhe_trend_summary else np.nan,

        "Research_Rate_Slope_per_s": result.rate_trend_summary.slope_per_s if result.rate_trend_summary else np.nan,
        "Research_Rate_PlateauScore": result.rate_trend_summary.plateau_score if result.rate_trend_summary else np.nan,
        "Research_Rate_MonotonicityRho": result.rate_trend_summary.monotonicity_rho if result.rate_trend_summary else np.nan,

        "Research_Reasoning": " | ".join(result.profile_reasoning),
        "Research_Interpretation": " | ".join(result.interpretation_lines),
        "Research_QCFlags": " | ".join(result.qc_flags),
    }


def Profile_cycles_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return pd.DataFrame({
        "CycleIndex": result.cycle_index,
        "CycleCenterTime_s": result.cycle_center_time_s,
        "HalfCycleTime_s": result.cycle_time_s,

        "ResearchCycleRate_Hz": result.rate_hz,
        "HoE_cents": result.hoe_cents,
        "rHE_cents": result.rhe_cents,

        # Clearer aliases
        "HoE_ResearchHalfExtent_cents": result.hoe_cents,
        "rHE_RelativeResearchHalfExtent_cents": result.rhe_cents,

        "LocalCV_ResearchCycleRate_%": result.local_cv_rate_percent,
        "LocalCV_HoE_%": result.local_cv_hoe_percent,
        "LocalCV_rHE_%": result.local_cv_rhe_percent,

        # Clearer aliases
        "LocalCV_HoE_ResearchHalfExtent_%": result.local_cv_hoe_percent,
        "LocalCV_rHE_RelativeResearchHalfExtent_%": result.local_cv_rhe_percent,

        "SteadyMask": result.steady_mask.astype(bool),
    })


def Profile_phases_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    rows = []
    for i, ph in enumerate(result.phases, start=1):
        rows.append({
            "PhaseNumber": i,
            "PhaseName": ph.name,
            "StartIndex": ph.start_idx,
            "EndIndex": ph.end_idx,
            "StartTime_s": ph.start_time_s,
            "EndTime_s": ph.end_time_s,
            "Duration_s": ph.duration_s,
            "NumCycles": ph.n_cycles,
            "MeanRate_Hz": ph.mean_rate_hz,
            "MeanHoE_cents": ph.mean_hoe_cents,
            "MeanRHE_cents": ph.mean_rhe_cents,

            # Clearer aliases
            "MeanHoE_ResearchHalfExtent_cents": ph.mean_hoe_cents,
            "MeanrHE_RelativeResearchHalfExtent_cents": ph.mean_rhe_cents,

            "CVRate_%": ph.cv_rate_percent,
            "CVHoE_%": ph.cv_hoe_percent,
            "CVRHE_%": ph.cv_rhe_percent,

            # Clearer aliases
            "CVHoE_ResearchHalfExtent_%": ph.cv_hoe_percent,
            "CVrHE_RelativeResearchHalfExtent_%": ph.cv_rhe_percent,
            "Notes": ph.notes,
        })
    return pd.DataFrame(rows)


def profile_trend_descriptors_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    """
    Export descriptive trend descriptors for HoE, rHE, and rate.

    This table intentionally avoids the words "model" and "model comparison".
    The labels are descriptive rule-based trend descriptors, not AIC/BIC/4PL
    model-selection outputs.
    """
    rows = []

    for item in [
        result.hoe_trend_summary,
        result.rhe_trend_summary,
        result.rate_trend_summary,
    ]:
        if item is None:
            continue

        rows.append({
            "Target": item.target_name,
            "TargetDescription": _research_metric_description(item.target_name),
            "TrendDescriptorLabel": item.label,
            "DescriptorBasis": "descriptive_rule_based_trend_no_AIC_BIC_4PL",
            "NPoints": item.n_points,
            "TrimmedNPoints": item.trimmed_n_points,
            "SlopePerS": item.slope_per_s,
            "DeltaPercent": item.delta_percent,
            "EarlyMedian": item.early_median,
            "CoreMedian": item.core_median,
            "LateMedian": item.late_median,
            "OnsetStrength": item.onset_strength,
            "ReleaseStrength": item.release_strength,
            "PlateauScore": item.plateau_score,
            "MonotonicityRho": item.monotonicity_rho,
            "VariabilityPercent": item.variability_percent,
            "ImportantNote": (
                "This row is a descriptive trend descriptor only. "
                "It is not a fitted 4PL/logistic model and does not use AIC or BIC."
            ),
        })

    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Backward-compatible aliases.
# Keep these so older GUI code does not break, but internally they now return
# the descriptive trend descriptor table.
# -------------------------------------------------------------------------
def Profile_models_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return profile_trend_descriptors_to_dataframe(result)


def Profile_model_comparison_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return profile_trend_descriptors_to_dataframe(result)


def research_profile_result_to_dict(result: ResearchProfileResult) -> Dict[str, float | str | bool]:
    return research_result_to_dict(result)


def profile_series_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return Profile_cycles_to_dataframe(result)


def profile_segment_summary_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return Profile_phases_to_dataframe(result)


def Profile_model_comparison_to_dataframe(result: ResearchProfileResult) -> pd.DataFrame:
    return Profile_models_to_dataframe(result)


def export_research_Profile_csvs(
    result: ResearchProfileResult,
    output_dir: str,
    base_name: Optional[str] = None,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)

    if base_name is None:
        base_name = os.path.splitext(result.filename)[0] if result.filename else "research_Profile"

    trend_descriptors_path = os.path.join(
        output_dir,
        f"{base_name}_research_Profile_trend_descriptors.csv",
    )

    paths = {
        "summary_csv": os.path.join(output_dir, f"{base_name}_research_Profile_summary.csv"),
        "cycles_csv": os.path.join(output_dir, f"{base_name}_research_Profile_cycles.csv"),
        "phases_csv": os.path.join(output_dir, f"{base_name}_research_Profile_phases.csv"),

        # Preferred name
        "trend_descriptors_csv": trend_descriptors_path,

        # Legacy internal alias only.
        # This points to the same descriptive trend descriptor file and is kept
        # so older code that expects "models_csv" does not break.
        "models_csv": trend_descriptors_path,
    }

    pd.DataFrame([research_result_to_dict(result)]).to_csv(paths["summary_csv"], index=False)
    Profile_cycles_to_dataframe(result).to_csv(paths["cycles_csv"], index=False)
    Profile_phases_to_dataframe(result).to_csv(paths["phases_csv"], index=False)
    profile_trend_descriptors_to_dataframe(result).to_csv(paths["trend_descriptors_csv"], index=False)

    return paths


def _add_gradient_background(ax, color_top="#0a1728", color_bottom="#0d1b2f", alpha: float = 1.0):
    cmap = LinearSegmentedColormap.from_list(
        "research_dark_panel_grad",
        ["#0a1728", "#0d1b2f"],
    )
    gradient = np.linspace(0, 1, 256).reshape(256, 1)
    ax.imshow(
        gradient,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        interpolation="bicubic",
        alpha=alpha,
        zorder=0,
    )


def _fmt_plot_value(value, fmt=".2f", suffix=""):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return f"{format(value, fmt)}{suffix}"
    except Exception:
        return "N/A"


def _clean_label(value: str) -> str:
    return str(value or "not_available").replace("_", " ")


def _style_card_axis(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#0a1728")
    ax.set_title(
        title,
        fontsize=10.8,
        fontweight="bold",
        color="#edf4ff",
        pad=9,
    )
    ax.set_xlabel(xlabel, fontsize=8.8, color="#edf4ff")
    ax.set_ylabel(ylabel, fontsize=8.8, color="#edf4ff")
    ax.tick_params(axis="both", labelsize=8.0, colors="#edf4ff")
    ax.grid(alpha=0.34, color="#35506d", linewidth=0.8, linestyle="--")
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#365f8a")
        spine.set_linewidth(0.9)


def _style_legend(leg):
    if leg is None:
        return

    frame = leg.get_frame()
    frame.set_facecolor("#0d1d31")
    frame.set_edgecolor("#3a638d")
    frame.set_alpha(0.94)

    for txt in leg.get_texts():
        txt.set_color("#edf4ff")

def _draw_small_note(ax, text, x=0.03, y=0.96, fontsize=7.2):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
        color="#dbeafe",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#0d1d31",
            edgecolor="#3a638d",
            alpha=0.94,
        ),
        zorder=5,
    )


def _draw_research_badge(ax, text="Optional research module"):
    ax.add_patch(
        FancyBboxPatch(
            (0.00, 0.00),
            1.00,
            1.00,
            boxstyle="round,pad=0.018,rounding_size=0.04",
            linewidth=0.9,
            edgecolor="#38bdf8",
            facecolor="#0d1d31",
            transform=ax.transAxes,
            zorder=1,
        )
    )
    ax.text(
        0.50,
        0.50,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#dbeafe",
        zorder=2,
    )


def _wrap_bullets(lines, width=68, max_bullets=4, max_lines=8):
    import textwrap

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
        out = out[:max_lines - 1] + ["• ..."]

    return "\n".join(out)

def _format_qc_flags_for_plot(flags, max_flags=3):
    """
    Short display version of QC flags for the Research Profile figure.

    The full QC flags remain available in the CSV export. This function only
    prevents long QC strings from being clipped inside the summary card.
    """
    flags = [str(flag).strip() for flag in (flags or []) if str(flag).strip()]

    if not flags:
        return "none"

    aliases = {
        "fragmented_behavior": "fragmented",
        "cropped_right_possible": "cropped right",
        "cropped_left_possible": "cropped left",
        "no_steady_core": "no steady core",
        "too_short_note": "short note",
        "too_few_cycles": "few cycles",
        "weak_vibrato": "weak vibrato",
        "poor_trend_description_hoe": "poor HoE trend",
        "poor_trend_description_rhe": "poor rHE trend",
        "poor_trend_description_rate": "poor rate trend",
        "invalid_extent_series": "invalid extent",
        "invalid_steady_core": "invalid steady core",
    }

    display = [aliases.get(flag, flag.replace("_", " ")) for flag in flags]

    if len(display) > max_flags:
        display = display[:max_flags] + [f"+{len(flags) - max_flags} more"]

    return ", ".join(display)


def _plot_trend(
    ax,
    cycle_time_s: np.ndarray,
    y: np.ndarray,
    summary: Optional[TrendDescriptorSummary],
    title: str,
    ylabel: str,
    options: Dict[str, float | str | bool],
):
    t = _as_float_array(cycle_time_s)
    y = _as_float_array(y)

    valid_obs = np.isfinite(t) & np.isfinite(y)

    if np.any(valid_obs):
        ax.plot(
            t[valid_obs],
            y[valid_obs],
            "o",
            markersize=4.0,
            alpha=0.78,
            color="#1d3557",
            markerfacecolor="white",
            markeredgewidth=1.0,
            label="Observed",
            zorder=3,
        )

    sm = _smooth_cycle_series(
        y,
        window_cycles=int(options["trend_savgol_window_cycles"]),
        polyorder=int(options["trend_savgol_polyorder"]),
    )

    valid_sm = np.isfinite(t) & np.isfinite(sm)
    tt = t[valid_sm]
    yy = sm[valid_sm]

    trim = max(0, int(options.get("trend_trim_cycles", 0)))

    if tt.size > (2 * trim + 2):
        ax.plot(
            tt[trim:-trim],
            yy[trim:-trim],
            linewidth=2.35,
            color="#f77f00",
            label="Smoothed trend",
            zorder=4,
        )

        if trim > 0:
            ax.plot(
                tt[:trim + 1],
                yy[:trim + 1],
                linewidth=1.25,
                linestyle="--",
                color="#94a3b8",
                label="Edge zone",
                zorder=2,
            )
            ax.plot(
                tt[-trim - 1:],
                yy[-trim - 1:],
                linewidth=1.25,
                linestyle="--",
                color="#94a3b8",
                zorder=2,
            )
    elif tt.size:
        ax.plot(
            tt,
            yy,
            linewidth=2.35,
            color="#f77f00",
            label="Smoothed trend",
            zorder=4,
        )

    if summary is not None and np.isfinite(summary.core_median):
        ax.axhline(
            summary.core_median,
            linestyle="--",
            linewidth=1.2,
            alpha=0.82,
            color="#4361ee",
            label="Core median",
            zorder=1,
        )

    label_txt = summary.label if summary is not None else "N/A"
    descriptor = _research_metric_description(summary.target_name if summary is not None else "")

    if descriptor:
        short_descriptor = (
            "Research/Profile descriptor.\n"
            "Not the same as Dynamic Extent."
        )
        _draw_small_note(ax, short_descriptor, x=0.03, y=0.96, fontsize=6.9)

    _style_card_axis(
        ax,
        f"{title} | trend: {_clean_label(label_txt)}",
        xlabel="Cycle center time (s)",
        ylabel=ylabel,
    )

    leg = ax.legend(fontsize=7.0, loc="best")
    _style_legend(leg)


def plot_research_profile_panel(
    result: ResearchProfileResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Create the optional Research Profile figure.

    This page is intentionally separated from the default report. It uses
    HoE/rHE research descriptors and should not be read as the same extent
    shown in Final Analysis or Dynamics Analysis.
    """
    plot_opts = dict(RESEARCH_PROFILE_DEFAULTS)

    base_name = os.path.basename(filename) if filename else (
        result.filename if result.filename else "Research Profile"
    )

    fig = plt.figure(figsize=(18.5, 11.4), facecolor="#07111f")
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.05],
        hspace=0.36,
        wspace=0.22,
    )

    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.065)

    fig.suptitle(
        f"Vibrato Scope 2.0 - Research Profile Analysis\n{base_name}",
        fontsize=16,
        fontweight="bold",
        color="#edf4ff",
        y=0.965,
    )

    # Small badge near title
    badge_ax = fig.add_axes([0.815, 0.925, 0.155, 0.038])
    badge_ax.axis("off")
    _draw_research_badge(badge_ax, "Optional research module")

    palette = {
        "pitch": "#1d3557",
        "vibrato": "#4361ee",
        "peak": "#ef4444",
        "trough": "#10b981",
        "hoe": "#00b4d8",
        "rhe": "#f77f00",
        "rate": "#1d3557",
        "cvhoe": "#00b4d8",
        "cvrhe": "#f77f00",
        "steady": "#2a9d8f",
        "onset": "#e63946",
        "release": "#9b5de5",
        "muted": "#64748b",
    }

    # ------------------------------------------------------------------
    # Panel A: contour + reference + extrema
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _add_gradient_background(ax1, color_top="#ffffff", color_bottom="#eef6ff")

    ax1.plot(
        result.times_uniform,
        result.centered_cents,
        color="#64748b",
        linewidth=1.15,
        alpha=0.78,
        label="Centered contour",
        zorder=2,
    )
    ax1.plot(
        result.times_uniform,
        result.vibrato_component_cents,
        color=palette["vibrato"],
        linewidth=1.95,
        label="Filtered vibrato contour",
        zorder=3,
    )

    if result.peaks_idx.size:
        ax1.scatter(
            result.times_uniform[result.peaks_idx],
            result.centered_cents[result.peaks_idx],
            s=26,
            color=palette["peak"],
            edgecolor="white",
            linewidth=0.45,
            label="Peaks",
            zorder=5,
        )

    if result.troughs_idx.size:
        ax1.scatter(
            result.times_uniform[result.troughs_idx],
            result.centered_cents[result.troughs_idx],
            s=26,
            color=palette["trough"],
            edgecolor="white",
            linewidth=0.45,
            label="Troughs",
            zorder=5,
        )

    ax1.axhline(
        0.0,
        color=palette["pitch"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.65,
        zorder=1,
    )

    _style_card_axis(
        ax1,
        "Contour relative to intended middle line and extrema",
        xlabel="Time (s)",
        ylabel="Cents relative to intended middle line",
    )

    leg1 = ax1.legend(fontsize=7.2, loc="best")
    _style_legend(leg1)

    # ------------------------------------------------------------------
    # Panel B: HoE / rHE time series
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _add_gradient_background(ax2, color_top="#ffffff", color_bottom="#f8fbff")

    tcyc = np.asarray(result.cycle_center_time_s, dtype=float)
    hoe = np.asarray(result.hoe_cents, dtype=float)
    rhe = np.asarray(result.rhe_cents, dtype=float)

    valid_hoe = np.isfinite(tcyc) & np.isfinite(hoe)
    valid_rhe = np.isfinite(tcyc) & np.isfinite(rhe)

    ax2.plot(
        tcyc[valid_rhe],
        rhe[valid_rhe],
        color=palette["rhe"],
        linewidth=1.85,
        linestyle="--",
        alpha=0.88,
        label=RESEARCH_RHE_LABEL,
        zorder=2,
    )

    ax2.scatter(
        tcyc[valid_rhe],
        rhe[valid_rhe],
        s=28,
        facecolors="none",
        edgecolors=palette["rhe"],
        marker="s",
        linewidths=0.9,
        zorder=4,
    )

    ax2.plot(
        tcyc[valid_hoe],
        hoe[valid_hoe],
        color=palette["hoe"],
        linewidth=2.55,
        alpha=1.0,
        marker="o",
        markersize=3.8,
        markerfacecolor=palette["hoe"],
        markeredgecolor="white",
        markeredgewidth=0.45,
        label=RESEARCH_HOE_LABEL,
        zorder=3,
    )

    if np.any(result.steady_mask):
        for s, e in _contiguous_true_runs(result.steady_mask):
            ax2.axvspan(
                result.cycle_center_time_s[s],
                result.cycle_center_time_s[e],
                color=palette["steady"],
                alpha=0.12,
                linewidth=0,
                zorder=1,
            )

    if np.isfinite(result.onset_candidate_time_s):
        ax2.axvline(
            result.onset_candidate_time_s,
            color=palette["onset"],
            linestyle="--",
            linewidth=1.1,
            alpha=0.88,
            zorder=5,
        )

    if np.isfinite(result.release_candidate_time_s):
        ax2.axvline(
            result.release_candidate_time_s,
            color=palette["release"],
            linestyle="--",
            linewidth=1.1,
            alpha=0.88,
            zorder=5,
        )

    try:
        overlap_mask = np.isfinite(hoe) & np.isfinite(rhe)
        if np.sum(overlap_mask) >= 3 and np.allclose(
            hoe[overlap_mask],
            rhe[overlap_mask],
            rtol=0.02,
            atol=1.0,
        ):
            _draw_small_note(
                ax2,
                "rHE nearly overlaps HoE in this note.\nBoth are research descriptors.",
                x=0.03,
                y=0.96,
                fontsize=7.0,
            )
    except Exception:
        pass

    _draw_small_note(
        ax2,
        "HoE/rHE are research descriptors,\nnot Dynamic Extent.",
        x=0.03,
        y=0.12,
        fontsize=7.0,
    )

    _style_card_axis(
        ax2,
        "HoE and rHE time series | steady core shaded",
        xlabel="Cycle center time (s)",
        ylabel="Research half-extent descriptor (cents)",
    )

    leg2 = ax2.legend(fontsize=7.1, loc="best")
    _style_legend(leg2)

    # ------------------------------------------------------------------
    # Panel C: local CV and steady detection
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    _add_gradient_background(ax3, color_top="#ffffff", color_bottom="#fbf8ff")

    ax3.plot(
        result.cycle_center_time_s,
        result.local_cv_rate_percent,
        color=palette["rate"],
        linewidth=2.0,
        label="Local CV research rate",
        zorder=3,
    )
    ax3.plot(
        result.cycle_center_time_s,
        result.local_cv_hoe_percent,
        color=palette["cvhoe"],
        linewidth=2.0,
        label="Local CV HoE",
        zorder=4,
    )
    ax3.plot(
        result.cycle_center_time_s,
        result.local_cv_rhe_percent,
        color=palette["cvrhe"],
        linewidth=2.0,
        label="Local CV rHE",
        zorder=5,
    )

    if np.any(result.steady_mask):
        y_candidates = [
            np.nanmax(result.local_cv_hoe_percent) if np.any(np.isfinite(result.local_cv_hoe_percent)) else np.nan,
            np.nanmax(result.local_cv_rhe_percent) if np.any(np.isfinite(result.local_cv_rhe_percent)) else np.nan,
            np.nanmax(result.local_cv_rate_percent) if np.any(np.isfinite(result.local_cv_rate_percent)) else np.nan,
        ]
        ymax = np.nanmax(y_candidates)
        if not np.isfinite(ymax) or ymax <= 0:
            ymax = 1.0

        stable_band = np.where(result.steady_mask, 1.0, np.nan)
        ax3.fill_between(
            result.cycle_center_time_s,
            0,
            stable_band * ymax,
            color=palette["steady"],
            alpha=0.10,
            label="Steady mask",
            zorder=1,
        )

    _style_card_axis(
        ax3,
        "Local variability and steady-core detection",
        xlabel="Cycle center time (s)",
        ylabel="Local CV (%)",
    )

    leg3 = ax3.legend(fontsize=7.1, loc="best")
    _style_legend(leg3)

    # ------------------------------------------------------------------
    # Panel D: HoE trend summary
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    _add_gradient_background(ax4, color_top="#ffffff", color_bottom="#eefcff")

    _plot_trend(
        ax4,
        result.cycle_center_time_s,
        result.hoe_cents,
        result.hoe_trend_summary,
        "HoE descriptive trend",
        "HoE research half-extent (cents)",
        plot_opts,
    )

    # ------------------------------------------------------------------
    # Panel E: rHE trend summary
    # ------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])
    _add_gradient_background(ax5, color_top="#ffffff", color_bottom="#fff9f2")

    _plot_trend(
        ax5,
        result.cycle_center_time_s,
        result.rhe_cents,
        result.rhe_trend_summary,
        "rHE descriptive trend",
        "rHE relative research half-extent (cents)",
        plot_opts,
    )

    # ------------------------------------------------------------------
    # Panel F: clean research summary card
    # ------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    _add_gradient_background(ax6, color_top="#ffffff", color_bottom="#f7fbff")
    ax6.axis("off")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)

    ax6.text(
        0.05,
        0.965,
        "Research Profile Summary",
        transform=ax6.transAxes,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color="#edf4ff",
    )

    key_rows = [
        ["Mode", "research / profile"],
        ["Profile", _clean_label(result.profile_label)],
        ["HoE trend", _clean_label(result.hoe_trend_label)],
        ["rHE trend", _clean_label(result.rhe_trend_label)],
        ["Rate trend", _clean_label(result.rate_trend_label)],
        ["Full mean HoE", _fmt_plot_value(result.full_mean_hoe_cents, ".2f", " cents")],
        ["Full mean rHE", _fmt_plot_value(result.full_mean_rhe_cents, ".2f", " cents")],
        ["Steady mean HoE", _fmt_plot_value(result.steady_mean_hoe_cents, ".2f", " cents")],
        ["Steady mean rHE", _fmt_plot_value(result.steady_mean_rhe_cents, ".2f", " cents")],
        ["Full vs steady HoE", _fmt_plot_value(result.full_vs_steady_hoe_delta_percent, ".2f", "%")],
        ["Full vs steady rHE", _fmt_plot_value(result.full_vs_steady_rhe_delta_percent, ".2f", "%")],
    ]

    table_ax = ax6.inset_axes([0.05, 0.515, 0.90, 0.380])
    table_ax.axis("off")

    tbl = table_ax.table(
        cellText=key_rows,
        colLabels=["Metric", "Value"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1],
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.85)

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

    # QC flags are displayed outside the table to avoid clipping.
    qc_display = _format_qc_flags_for_plot(result.qc_flags)

    ax6.text(
        0.05,
        0.485,
        f"QC: {qc_display}",
        transform=ax6.transAxes,
        ha="left",
        va="top",
        fontsize=6.95,
        color="#edf4ff",
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="#0b1a2e",
            edgecolor="#365f8a",
            alpha=0.98,
        ),
        zorder=5,
    )

    interpretation_lines = []

    interpretation_lines.append(
        "HoE/rHE are research-only descriptors and should not be read as Dynamic Extent."
    )

    if result.interpretation_lines:
        interpretation_lines.extend(result.interpretation_lines[:3])

    if result.profile_reasoning:
        interpretation_lines.extend(result.profile_reasoning[:2])

    interpretation_text = _wrap_bullets(
        interpretation_lines,
        width=70,
        max_bullets=4,
        max_lines=8,
    )

    interp_ax = ax6.inset_axes([0.05, 0.225, 0.90, 0.220])
    interp_ax.axis("off")
    interp_ax.text(
        0.00,
        1.00,
        "Research interpretation",
        transform=interp_ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#edf4ff",
    )
    interp_ax.text(
        0.00,
        0.78,
        interpretation_text,
        transform=interp_ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#edf4ff",
        linespacing=1.13,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#0b1a2e",
            edgecolor="#365f8a",
            alpha=0.98,
        ),
    )

    phase_lines = []
    for ph in result.phases[:3]:
        phase_lines.append(
            f"{_clean_label(ph.name)}: {ph.n_cycles} cycles | "
            f"rate {_fmt_plot_value(ph.mean_rate_hz, '.2f', ' Hz')} | "
            f"HoE {_fmt_plot_value(ph.mean_hoe_cents, '.2f', ' c')}"
        )

    if phase_lines:
        phase_text = _wrap_bullets(
            phase_lines,
            width=70,
            max_bullets=3,
            max_lines=5,
        )
    else:
        phase_text = "• No phase summary available."

    phase_ax = ax6.inset_axes([0.05, 0.070, 0.90, 0.135])
    phase_ax.axis("off")
    phase_ax.text(
        0.00,
        1.00,
        "Phase summary",
        transform=phase_ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#edf4ff",
    )
    phase_ax.text(
        0.00,
        0.74,
        phase_text,
        transform=phase_ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        color="#dbeafe",
        linespacing=1.10,
    )

    ax6.text(
        0.05,
        0.030,
        "This optional page is intended for research experts and Profile inspection.",
        transform=ax6.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="#b7c9e6",
    )

    if save_path is None:
        save_path = "research_Profile_analysis.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path