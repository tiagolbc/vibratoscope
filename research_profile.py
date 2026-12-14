from __future__ import annotations

"""
research_profile.py
===================

Research-oriented vibrato Profile module for Vibrato Scope.

This module is intentionally different from the dynamic contour module.
It works mainly in the cycle domain, using HoE / rHE time series, robust
full-vs-steady comparison, descriptive trend descriptors, explicit phase
summaries, Profile labels, onset-transition duration descriptors, and QC flags.

Units and wording (2.2.0)
-------------------------
The cycle-domain series (rate, HoE, rHE) hold one value per HALF-cycle
(extremum to next extremum). Option names ending in "_cycles" count
half-cycles (kept for compatibility). Exported counts named "Cycles" are
full cycles; "HalfCycles" counts are given beside them. CVs and the
irregularity test use non-overlapping full cycles. Labels are rule-based
descriptions with heuristic thresholds (no normative source); the texts
describe the contour and do not state a cause or an intention.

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
    "successive extrema around a local middle line (smoothed mean of the peak "
    "and trough envelopes). "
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

    # ---- 2.2.0 ----
    # Label uncertain_short_excerpt below this number of FULL cycles.
    "min_full_cycles_for_profile": 5.0,
    # Irregularity: cycle-to-cycle variation (see _roughness_percent) of the
    # full-cycle extent / rate, in percent. Heuristic defaults.
    "irregular_extent_roughness_percent": 15.0,
    "irregular_rate_roughness_percent": 8.0,
    # A deciding value within this relative distance of its threshold adds
    # the QC flag borderline_label.
    "borderline_margin_ratio": 0.20,
    # Monotonic trend: total change (late - early) relative to the central
    # level. Replaces the absolute slopes strong_slope_* (kept above for
    # compatibility, no longer used), which did not scale with the size of
    # the series or with the duration.
    "monotonic_min_relative_change": 0.20,
    # Edge extremum kept only if its swing is at least this share of the next one.
    "edge_extremum_min_swing_ratio": 0.6,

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
    n_cycles: float  # full cycles (2.2.0); 2.1.x stored the number of half-cycles
    mean_rate_hz: float = np.nan
    mean_hoe_cents: float = np.nan
    mean_rhe_cents: float = np.nan
    cv_rate_percent: float = np.nan
    cv_hoe_percent: float = np.nan
    cv_rhe_percent: float = np.nan
    notes: str = ""
    n_half_cycles: int = 0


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
    variability_percent: float = np.nan  # 2.2.0: cycle-to-cycle variation (%), see _roughness_percent
    label: str = "undetermined"
    early_change: float = np.nan   # (early - central) / central, signed
    late_change: float = np.nan    # (late - central) / central, signed
    plateau_score_mid: float = np.nan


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

    # ---- 2.2.0 ----
    full_cycle_time_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    full_cycle_rate_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    full_cycle_extent_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    n_full_cycles: float = np.nan
    extent_roughness_percent: float = np.nan
    rate_roughness_percent: float = np.nan
    profile_confidence: str = "not_available"   # clear | borderline | not_available
    profile_text: str = "not_available"
    options_used: Dict[str, float | str | bool] = field(default_factory=dict)


class TooFewCyclesError(ValueError):
    """Raised by _prepare_cycle_domain_series when the excerpt holds too few
    vibrato half-cycles; analyze_research_profile turns it into the label
    uncertain_short_excerpt."""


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

    upper_interp = PchipInterpolator(peak_t, peak_y, extrapolate=False)
    lower_interp = PchipInterpolator(trough_t, trough_y, extrapolate=False)

    # held at the end values outside the extrema (no extrapolation)
    upper_env = np.asarray(upper_interp(np.clip(t_uniform, peak_t[0], peak_t[-1])), dtype=float)
    lower_env = np.asarray(lower_interp(np.clip(t_uniform, trough_t[0], trough_t[-1])), dtype=float)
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
        raise TooFewCyclesError("Too few valid contour points for Profile analysis.")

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

    # 2.2.0: an extremum at either end whose swing to its neighbour is less
    # than edge_extremum_min_swing_ratio of the next swing (values of the
    # unfiltered contour) is not a vibrato extremum. It is typically the
    # pre- or post-ringing of the band-pass at a vibrato onset or offset
    # from a straight tone (the "trough" sits on the straight tone) and it
    # produced a first half-cycle of half the true extent.
    contour_valid = contour_cents[valid]
    edge_ratio = float(opts.get("edge_extremum_min_swing_ratio", 0.6))
    kept = extrema_idx_valid
    for first in (True, False):
        if kept.size >= 4 and edge_ratio > 0:
            a, b, c = (kept[0], kept[1], kept[2]) if first else (kept[-1], kept[-2], kept[-3])
            swing_edge = abs(contour_valid[b] - contour_valid[a])
            swing_next = abs(contour_valid[c] - contour_valid[b])
            if swing_next > 0 and swing_edge < edge_ratio * swing_next:
                kept = kept[1:] if first else kept[:-1]
    removed = set(int(i) for i in extrema_idx_valid) - set(int(i) for i in kept)
    if removed:
        extrema_idx_valid = kept
        peaks_idx_valid = np.asarray([i for i in peaks_idx_valid if int(i) not in removed], dtype=int)
        troughs_idx_valid = np.asarray([i for i in troughs_idx_valid if int(i) not in removed], dtype=int)

    if extrema_idx_valid.size < 7:
        raise TooFewCyclesError("Too few vibrato extrema were detected for Research Profile Analysis.")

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
        raise TooFewCyclesError("Too few peaks/troughs to build intended middle line.")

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
        raise TooFewCyclesError("Too few valid peaks/troughs to build intended middle line.")

    # 2.2.0: outside the first / last detected extremum each envelope is held
    # at its end value. The cubic extrapolation used before diverged where
    # there is no vibrato (for 1 s of straight tone before the vibrato the
    # middle line reached thousands of cents, the reference pitch 41 Hz
    # instead of 220 Hz, and the rHE of the first half-cycles was biased
    # through the smoothing of the middle line).
    upper_env_interp = PchipInterpolator(peak_t, peak_y, extrapolate=False)
    lower_env_interp = PchipInterpolator(trough_t, trough_y, extrapolate=False)

    upper_env_cents = np.asarray(upper_env_interp(np.clip(t_uniform, peak_t[0], peak_t[-1])), dtype=float)
    lower_env_cents = np.asarray(lower_env_interp(np.clip(t_uniform, trough_t[0], trough_t[-1])), dtype=float)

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

    # 2.2.0: before the first and after the last extremum there are no
    # envelopes. There the middle line is the rolling median of the contour
    # itself (window reference_window_s), cross-faded over 0.1 s, so a
    # straight tone before the vibrato lies on the middle line.
    t_first = float(min(peak_t[0], trough_t[0]))
    t_last = float(max(peak_t[-1], trough_t[-1]))
    slow = _rolling_nanmedian(
        contour_cents, _window_samples_from_s(float(opts["reference_window_s"]), fs=fs, force_odd=True, minimum=5))
    fade = 0.1
    w_env = np.clip(1.0 - np.maximum(t_first - t_uniform, t_uniform - t_last) / fade, 0.0, 1.0)
    use = np.isfinite(slow)
    intended_midline_cents_uniform = np.where(
        use, w_env * intended_midline_cents_uniform + (1.0 - w_env) * np.where(use, slow, 0.0),
        intended_midline_cents_uniform)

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
        raise TooFewCyclesError("Too few valid half-cycles for Research Profile Analysis.")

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
    early_change: float,
    late_change: float,
    plateau_whole: float,
    plateau_mid: float,
    monotonicity_rho: float,
    roughness_percent: float,
    options: Dict[str, float | str | bool],
    is_rate: bool = False,
) -> str:
    """Descriptive trend label of one half-cycle series (2.2.0 rules).

    early_change / late_change: (median of the first / last 20 % of the
    trimmed, smoothed series - median of its central 40 %) / central median.
    plateau_whole / plateau_mid: share of the whole trimmed span / of its
    central 40 % that lies within the plateau tolerance of the central
    median. roughness_percent: cycle-to-cycle variability (see
    _roughness_percent).

    Order of the rules:
    0. cycle-to-cycle variability above the irregularity threshold
       -> variable_or_fragmented (tested first: a shape read from an
       irregular series is not meaningful);
    1. change in the same direction on both sides of the centre, total
       relative change >= monotonic_min_relative_change and
       |Spearman rho| >= monotonicity_threshold -> monotonic_increase /
       monotonic_decrease (relative, so it scales with the size of the
       series and with the duration);
    2. early and late parts lower than the centre by rise_drop_ratio, with
       a plateau in the centre -> rise_plateau_fall; only early ->
       rising_to_plateau; only late -> steady_to_release;
    3. neither, and >= 85 % of the whole span on the plateau -> steady_plateau;
    4. otherwise mixed_trend.

    The thresholds are heuristic defaults without a normative source.
    """
    thr = float(options["rise_drop_ratio"])
    half = 0.5 * thr
    mono_thr = float(options["monotonicity_threshold"])
    mono_change = float(options.get("monotonic_min_relative_change", 0.20))
    rough_thr = float(options.get(
        "irregular_rate_roughness_percent" if is_rate else "irregular_extent_roughness_percent",
        8.0 if is_rate else 15.0))

    if not (np.isfinite(early_change) and np.isfinite(late_change)):
        return "undetermined"
    if np.isfinite(roughness_percent) and roughness_percent >= rough_thr:
        return "variable_or_fragmented"

    e, l = float(early_change), float(late_change)
    rho = monotonicity_rho if np.isfinite(monotonicity_rho) else 0.0
    if e <= -half and l >= half and (l - e) >= mono_change and rho >= mono_thr:
        return "monotonic_increase"
    if e >= half and l <= -half and (e - l) >= mono_change and rho <= -mono_thr:
        return "monotonic_decrease"

    mid_ok = np.isfinite(plateau_mid) and plateau_mid >= 0.80
    if e <= -thr and l <= -thr:
        return "rise_plateau_fall" if mid_ok else "mixed_trend"
    if e <= -thr and abs(l) < thr:
        return "rising_to_plateau" if mid_ok else "mixed_trend"
    if abs(e) < thr and l <= -thr:
        return "steady_to_release" if mid_ok else "mixed_trend"
    if abs(e) < thr and abs(l) < thr and np.isfinite(plateau_whole) and plateau_whole >= 0.85:
        return "steady_plateau"
    return "mixed_trend"


def _roughness_percent(series: np.ndarray) -> float:
    """Cycle-to-cycle variability: 100 * SD(successive differences) / sqrt(2) / mean.

    For independent values this equals the coefficient of variation; unlike
    the CV it is not raised by a slow rise or fall of the series, so it
    separates irregularity from envelope shape.
    """
    x = _as_float_array(series)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.nan
    m = float(np.mean(x))
    if m == 0:
        return np.nan
    return float(100.0 * np.std(np.diff(x), ddof=1) / np.sqrt(2.0) / abs(m))


def _full_cycle_series(
    cycle_center_time_s: np.ndarray,
    cycle_time_s: np.ndarray,
    values: np.ndarray,
    start: int = 0,
    end: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-overlapping full cycles built from pairs of adjacent half-cycles.

    Returns (centre time, rate in Hz, mean of the two half-cycle values) for
    the pairs (start, start+1), (start+2, start+3), ... up to end inclusive.
    The rate is 1 / (sum of the two half-cycle durations), so successive
    values share no extremum-to-extremum interval. The mean of a rising and
    a falling half-cycle cancels a linear pitch glide in HoE.
    """
    tc = _as_float_array(cycle_center_time_s)
    dt = _as_float_array(cycle_time_s)
    v = _as_float_array(values)
    n = min(tc.size, dt.size, v.size)
    if end is None:
        end = n - 1
    end = min(int(end), n - 1)
    t_out, r_out, v_out = [], [], []
    j = max(0, int(start))
    while j + 1 <= end:
        t_end_first = tc[j] + 0.5 * dt[j]
        t_start_second = tc[j + 1] - 0.5 * dt[j + 1]
        contiguous = abs(t_end_first - t_start_second) <= 1e-6 + 0.02 * (dt[j] + dt[j + 1])
        period = dt[j] + dt[j + 1]
        if contiguous and np.isfinite(period) and period > 0:
            t_out.append(0.5 * (tc[j] - 0.5 * dt[j] + tc[j + 1] + 0.5 * dt[j + 1]))
            r_out.append(1.0 / period)
            v_out.append(0.5 * (v[j] + v[j + 1]))
            j += 2
        else:
            j += 1
    return np.asarray(t_out, dtype=float), np.asarray(r_out, dtype=float), np.asarray(v_out, dtype=float)


def _trend_input_series(series: np.ndarray, target_name: str) -> np.ndarray:
    """Series given to the trend smoothing. For HoE, each value is averaged
    with the next one: under a pitch glide the HoE of rising and falling
    half-cycles alternates (30 / 70 cents for a 50-cent vibrato with a
    400 cents/s glide), and the mean of a rising and a falling half-cycle
    cancels a linear glide."""
    y = _as_float_array(series).copy()
    if str(target_name).strip().lower() == "hoe" and y.size >= 2:
        y[:-1] = 0.5 * (y[:-1] + y[1:])
        y[-1] = y[-2]
    return y


def _build_trend_descriptor(
    cycle_center_time_s: np.ndarray,
    series: np.ndarray,
    target_name: str,
    steady_run: Optional[Tuple[int, int]],
    options: Dict[str, float | str | bool],
    roughness_percent: Optional[float] = None,
) -> TrendDescriptorSummary:
    """Trend descriptors of one half-cycle series.

    2.2.0: the reference level ("core") is the median of the central 40 % of
    the trimmed, smoothed series, and PlateauScore is the share of the WHOLE
    trimmed span within the plateau tolerance of it. In 2.1.x both were taken
    inside the steady run, which had been selected for being steady, so the
    score was close to 1 for any note. steady_run is kept in the signature
    and no longer used.
    """
    t = _as_float_array(cycle_center_time_s)
    y = _as_float_array(series)

    sm = _smooth_cycle_series(
        _trend_input_series(y, target_name),
        window_cycles=int(options["trend_savgol_window_cycles"]),
        polyorder=int(options["trend_savgol_polyorder"]),
    )

    tt, yy = _trim_edges(t, sm, int(options["trend_trim_cycles"]))

    if tt.size < 5:
        return TrendDescriptorSummary(
            target_name=target_name,
            n_points=int(np.sum(np.isfinite(y))),
            trimmed_n_points=int(tt.size),
            label="insufficient_data",
        )

    early_n = max(2, int(np.ceil(tt.size * 0.20)))
    late_n = early_n
    early_median = _safe_nanmedian(yy[:early_n])
    late_median = _safe_nanmedian(yy[-late_n:])

    mid0 = int(np.floor(tt.size * 0.30))
    mid1 = max(mid0 + 1, int(np.ceil(tt.size * 0.70)))
    core_slice = yy[mid0:mid1]
    core_median = _safe_nanmedian(core_slice)
    if not np.isfinite(core_median):
        core_median = _safe_nanmedian(yy)

    denom = max(abs(core_median), 1e-9)
    early_change = float((early_median - core_median) / denom) if np.isfinite(early_median) else np.nan
    late_change = float((late_median - core_median) / denom) if np.isfinite(late_median) else np.nan
    onset_strength = max(0.0, -early_change) if np.isfinite(early_change) else np.nan
    release_strength = max(0.0, -late_change) if np.isfinite(late_change) else np.nan

    # Absolute floors in the unit of the series (cents, or Hz for rate).
    is_rate = str(target_name).strip().lower().startswith("rate")
    tol_floor = float(options.get("plateau_tol_floor_rate_hz", 0.2)) if is_rate else 3.0
    tol = max(tol_floor, float(options["plateau_tol_ratio"]) * abs(core_median))
    plateau_score = float(np.mean(np.abs(yy - core_median) <= tol)) if yy.size else np.nan
    plateau_mid = float(np.mean(np.abs(core_slice - core_median) <= tol)) if core_slice.size else np.nan

    if roughness_percent is None:
        raw = y[np.isfinite(y)]
        pairs = 0.5 * (raw[0:raw.size - raw.size % 2:2] + raw[1::2]) if raw.size >= 2 else raw
        roughness_percent = _roughness_percent(pairs)
    variability_percent = float(roughness_percent) if roughness_percent is not None and np.isfinite(roughness_percent) else np.nan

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
        delta_percent = float((late_median - early_median) / denom * 100.0)
    else:
        delta_percent = np.nan

    label = _classify_trend_label(
        early_change=early_change,
        late_change=late_change,
        plateau_whole=plateau_score,
        plateau_mid=plateau_mid,
        monotonicity_rho=monotonicity_rho,
        roughness_percent=variability_percent,
        options=options,
        is_rate=is_rate,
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
        early_change=early_change,
        late_change=late_change,
        plateau_score_mid=plateau_mid,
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
        # 2.2.0: a run shorter than steady_min_cycles is not a steady core
        # (2.1.x fell back to the longest run of any length, even a single
        # half-cycle, whose CVs are undefined).
        if valid_runs:
            lengths = [e - s + 1 for s, e in valid_runs]
            run = valid_runs[int(np.argmax(lengths))]

    return local_cv_rate, local_cv_hoe, local_cv_rhe, steady_mask, run


def _summarize_phase(
    name: str,
    start: int,
    end: int,
    cycle_center_time_s: np.ndarray,
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
    cycle_time_s: Optional[np.ndarray] = None,
) -> ResearchPhase:
    idx = slice(start, end + 1)
    n_half = int(end - start + 1)
    if cycle_time_s is not None:
        # 2.2.0: CVs from non-overlapping full cycles (see _full_cycle_series).
        _, rate_fc, hoe_fc = _full_cycle_series(cycle_center_time_s, cycle_time_s, hoe_cents, start, end)
        _, _, rhe_fc = _full_cycle_series(cycle_center_time_s, cycle_time_s, rhe_cents, start, end)
        cv_rate, cv_hoe, cv_rhe = _cv_percent(rate_fc), _cv_percent(hoe_fc), _cv_percent(rhe_fc)
    else:
        cv_rate, cv_hoe, cv_rhe = _cv_percent(rate_hz[idx]), _cv_percent(hoe_cents[idx]), _cv_percent(rhe_cents[idx])
    return ResearchPhase(
        name=name,
        start_idx=start,
        end_idx=end,
        start_time_s=float(cycle_center_time_s[start]),
        end_time_s=float(cycle_center_time_s[end]),
        duration_s=float(cycle_center_time_s[end] - cycle_center_time_s[start]),
        n_cycles=0.5 * n_half,
        mean_rate_hz=_safe_nanmean(rate_hz[idx]),
        mean_hoe_cents=_safe_nanmean(hoe_cents[idx]),
        mean_rhe_cents=_safe_nanmean(rhe_cents[idx]),
        cv_rate_percent=cv_rate,
        cv_hoe_percent=cv_hoe,
        cv_rhe_percent=cv_rhe,
        n_half_cycles=n_half,
    )


def _build_phase_summaries(
    cycle_center_time_s: np.ndarray,
    rate_hz: np.ndarray,
    hoe_cents: np.ndarray,
    rhe_cents: np.ndarray,
    steady_run: Optional[Tuple[int, int]],
    onset_idx: Optional[int],
    release_idx: Optional[int],
    cycle_time_s: Optional[np.ndarray] = None,
) -> List[ResearchPhase]:
    n = cycle_center_time_s.size
    phases: List[ResearchPhase] = []

    if n == 0:
        return phases

    if steady_run is None:
        phases.append(_summarize_phase("full_excerpt", 0, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))
        return phases

    s0, s1 = steady_run

    if onset_idx is not None and onset_idx < s0:
        phases.append(_summarize_phase("onset_transition", onset_idx, s0 - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))
    elif s0 > 0:
        phases.append(_summarize_phase("pre_steady", 0, s0 - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))

    phases.append(_summarize_phase("steady_core", s0, s1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))

    if release_idx is not None and release_idx > s1:
        phases.append(_summarize_phase("release_transition", release_idx, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))
    elif s1 < n - 1:
        phases.append(_summarize_phase("post_steady", s1 + 1, n - 1, cycle_center_time_s, rate_hz, hoe_cents, rhe_cents, cycle_time_s))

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
    # full cycles (2.2.0; 2.1.x stored the number of half-cycles)
    metrics["onset_transition_cycles"] = 0.5 * float(s0 - onset_idx)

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


PROFILE_LABEL_TEXT: Dict[str, str] = {
    "uncertain_short_excerpt": "too few vibrato cycles to describe",
    "fragmented_multiphase": "irregular (high cycle-to-cycle variability)",
    "rise_plateau_fall": "extent rises, holds, then falls",
    "rising_to_plateau": "extent rises, then holds",
    "steady_to_release": "extent holds, then falls",
    "steady_plateau_excerpt": "steady extent",
    "steady_plateau": "steady",
    "monotonic_increase": "increases throughout",
    "monotonic_decrease": "decreases throughout",
    "uncertain_Profile": "no single pattern",
    "variable_or_fragmented": "irregular (high cycle-to-cycle variability)",
    "mixed_trend": "no single pattern",
    "insufficient_data": "not available (too few cycles)",
    "undetermined": "not available",
}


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
    extent_roughness_percent: float = np.nan,
    rate_roughness_percent: float = np.nan,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> Tuple[str, List[str], List[str]]:
    """Profile label (2.2.0 order of rules).

    1. too_few_cycles -> uncertain_short_excerpt.
    2. Cycle-to-cycle variability of the full-cycle extent or rate above the
       irregularity thresholds -> fragmented_multiphase. This is tested
       before any envelope shape, and it grows with irregularity.
    3. HoE trend label (rise_plateau_fall, rising_to_plateau,
       steady_to_release, steady_plateau, monotonic_increase/decrease).
    4. Otherwise uncertain_Profile.

    "borderline_label" is appended to qc_flags when a deciding value lies
    within borderline_margin_ratio of its threshold, or when the HoE and rHE
    trends disagree. The rHE and rate summaries are used for this check and
    for the text.
    """
    opts = dict(RESEARCH_PROFILE_DEFAULTS)
    if options:
        opts.update(options)
    reasoning: List[str] = []
    interpretation: List[str] = []

    if "too_few_cycles" in qc_flags:
        return (
            "uncertain_short_excerpt",
            ["Too few vibrato cycles were available for a profile label."],
            ["The excerpt is too short to describe a pattern; values that could not be computed are not available."],
        )

    thr_e = float(opts.get("irregular_extent_roughness_percent", 15.0))
    thr_r = float(opts.get("irregular_rate_roughness_percent", 8.0))
    margin = float(opts.get("borderline_margin_ratio", 0.20))

    def near(value: float, threshold: float) -> bool:
        return bool(np.isfinite(value) and threshold > 0 and abs(value - threshold) <= margin * threshold)

    borderline = near(extent_roughness_percent, thr_e) or near(rate_roughness_percent, thr_r)
    irregular_e = bool(np.isfinite(extent_roughness_percent) and extent_roughness_percent >= thr_e)
    irregular_r = bool(np.isfinite(rate_roughness_percent) and rate_roughness_percent >= thr_r)

    def finish(label: str) -> Tuple[str, List[str], List[str]]:
        if borderline and "borderline_label" not in qc_flags:
            qc_flags.append("borderline_label")
        if borderline:
            interpretation.append("A deciding value is close to its threshold; the label could change with small measurement differences.")
        return label, reasoning, interpretation

    if irregular_e or irregular_r:
        parts = []
        if irregular_e:
            parts.append(f"extent varies by {extent_roughness_percent:.0f} % from cycle to cycle (threshold {thr_e:.0f} %)")
        if irregular_r:
            parts.append(f"rate varies by {rate_roughness_percent:.0f} % from cycle to cycle (threshold {thr_r:.0f} %)")
        reasoning.append("Cycle-to-cycle variability is high: " + "; ".join(parts) + ".")
        interpretation.append("The vibrato is irregular from cycle to cycle; no envelope shape is assigned.")
        return finish("fragmented_multiphase")

    label = hoe_summary.label
    thr = float(opts["rise_drop_ratio"])
    for value in (getattr(hoe_summary, "early_change", np.nan), getattr(hoe_summary, "late_change", np.nan)):
        if np.isfinite(value) and (abs(abs(value) - thr) <= margin * thr):
            borderline = True
    shape_labels = {"rise_plateau_fall", "rising_to_plateau", "steady_to_release", "steady_plateau",
                    "monotonic_increase", "monotonic_decrease"}
    if label in shape_labels and rhe_summary is not None and rhe_summary.label not in (label, "insufficient_data", "undetermined"):
        borderline = True
        reasoning.append(f"The rHE trend ({PROFILE_LABEL_TEXT.get(rhe_summary.label, rhe_summary.label)}) differs from the HoE trend.")

    texts = {
        "rise_plateau_fall": ("HoE is lower at the start and at the end than in the middle of the note.",
                              "Extent rises, holds, then falls."),
        "rising_to_plateau": ("HoE is lower at the start than in the middle and stays level to the end.",
                              "Extent rises, then holds."),
        "steady_to_release": ("HoE is level from the start and lower at the end.",
                              "Extent holds, then falls."),
        "steady_plateau": ("HoE stays within the plateau tolerance of its central level over at least 85 % of the analysed span.",
                           "Extent is steady over the excerpt."),
        "monotonic_increase": ("HoE increases from the start to the end without levelling off.",
                               "Extent increases throughout."),
        "monotonic_decrease": ("HoE decreases from the start to the end without levelling off.",
                               "Extent decreases throughout."),
    }
    if label in texts:
        reasoning.append(texts[label][0])
        interpretation.append(texts[label][1])
        out_label = "steady_plateau_excerpt" if label == "steady_plateau" else label
    else:
        reasoning.append("The HoE trajectory does not match one of the described patterns.")
        interpretation.append("No single extent pattern describes this note.")
        out_label = "uncertain_Profile"

    if rate_summary is not None and rate_summary.label not in ("steady_plateau", "insufficient_data", "undetermined"):
        interpretation.append(f"Rate trend: {PROFILE_LABEL_TEXT.get(rate_summary.label, rate_summary.label)}.")
    return finish(out_label)


def _short_excerpt_result(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    filename: str,
    opts: Dict[str, float | str | bool],
    qc_flags: List[str],
    reason: str,
) -> "ResearchProfileResult":
    """Result for an excerpt with too few vibrato cycles: label
    uncertain_short_excerpt, QC flag too_few_cycles, every value NaN."""
    empty_f = np.array([], dtype=float)
    empty_i = np.array([], dtype=int)
    try:
        t_u, f_u = _resample_to_uniform_time(times, pitch_hz, float(opts["resample_fs"]), str(opts["resample_method"]))
    except Exception:
        t_u, f_u = None, None
    if t_u is None or f_u is None:
        t_u, f_u = empty_f, empty_f
    nan_like = np.full_like(t_u, np.nan, dtype=float)
    flags = list(qc_flags)
    for flag in ("too_few_cycles",):
        if flag not in flags:
            flags.append(flag)
    label, reasoning, interpretation = _assign_Profile(
        None, None, None,
        TrendDescriptorSummary("HoE", 0, 0, label="insufficient_data"),
        TrendDescriptorSummary("rHE", 0, 0, label="insufficient_data"),
        TrendDescriptorSummary("Rate", 0, 0, label="insufficient_data"),
        np.nan, np.nan, flags, options=opts,
    )
    reasoning.append(reason)
    return ResearchProfileResult(
        filename=os.path.basename(filename) if filename else "",
        times_uniform=t_u,
        pitch_uniform_hz=f_u,
        reference_pitch_hz=nan_like,
        centered_cents=nan_like.copy(),
        vibrato_component_cents=nan_like.copy(),
        extrema_idx=empty_i,
        peaks_idx=empty_i,
        troughs_idx=empty_i,
        cycle_index=empty_i,
        cycle_time_s=empty_f,
        cycle_center_time_s=empty_f,
        rate_hz=empty_f,
        hoe_cents=empty_f,
        rhe_cents=empty_f,
        local_cv_rate_percent=empty_f,
        local_cv_hoe_percent=empty_f,
        local_cv_rhe_percent=empty_f,
        steady_mask=np.array([], dtype=bool),
        hoe_trend_label="insufficient_data",
        rhe_trend_label="insufficient_data",
        rate_trend_label="insufficient_data",
        profile_label=label,
        profile_reasoning=reasoning,
        interpretation_lines=interpretation,
        qc_flags=flags,
        phases=[],
        n_full_cycles=0.0,
        profile_confidence="not_available",
        profile_text=PROFILE_LABEL_TEXT.get(label, label),
        options_used=dict(opts),
    )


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

    # 2.2.0: an excerpt with too few vibrato cycles returns the label
    # uncertain_short_excerpt with the QC flag too_few_cycles and NaN values.
    # 2.1.x raised here, so that label could never be produced.
    try:
        prepared = _prepare_cycle_domain_series(times, pitch_hz, options=opts)
    except TooFewCyclesError as exc:
        return _short_excerpt_result(times, pitch_hz, filename, opts, qc_flags, str(exc))

    cycle_center_time_s = prepared["cycle_center_time_s"]
    cycle_time_s = prepared["cycle_time_s"]
    rate_hz = prepared["rate_hz"]
    hoe_cents = prepared["hoe_cents"]
    rhe_cents = prepared["rhe_cents"]

    # Non-overlapping full cycles (rate, extent), used for every CV and for
    # the irregularity test.
    fc_time, fc_rate, fc_hoe = _full_cycle_series(cycle_center_time_s, cycle_time_s, hoe_cents)
    _, _, fc_rhe = _full_cycle_series(cycle_center_time_s, cycle_time_s, rhe_cents)
    n_full_cycles = 0.5 * float(cycle_center_time_s.size)
    extent_roughness = _roughness_percent(fc_hoe)
    rate_roughness = _roughness_percent(fc_rate)

    if n_full_cycles < float(opts.get("min_full_cycles_for_profile", 5.0)):
        qc_flags.append("too_few_cycles")
    if np.isfinite(_safe_nanmedian(hoe_cents)) and _safe_nanmedian(hoe_cents) < float(opts["weak_vibrato_threshold_cents"]):
        qc_flags.append("weak_vibrato")

    local_cv_rate, local_cv_hoe, local_cv_rhe, steady_mask, steady_run = _find_steady_run(rate_hz, hoe_cents, rhe_cents, opts)
    if steady_run is None:
        qc_flags.append("no_steady_core")
    else:
        min_run = max(2, int(opts["steady_min_cycles"]))
        long_runs = [r for r in _contiguous_true_runs(steady_mask) if (r[1] - r[0] + 1) >= min_run]
        if len(long_runs) > 1:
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
        cycle_center_time_s, hoe_cents, "HoE", steady_run=steady_run, options=opts,
        roughness_percent=extent_roughness,
    )
    rhe_summary = _build_trend_descriptor(
        cycle_center_time_s, rhe_cents, "rHE", steady_run=steady_run, options=opts,
        roughness_percent=_roughness_percent(fc_rhe),
    )
    rate_summary = _build_trend_descriptor(
        cycle_center_time_s, rate_hz, "Rate", steady_run=steady_run, options=opts,
        roughness_percent=rate_roughness,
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
    # 2.2.0: CVs over non-overlapping full cycles. The 2.1.x rate CV used
    # values that each averaged two overlapping periods (about 25 % too
    # low); the HoE CV used half-cycles, whose rising and falling values
    # alternate under a pitch glide (37 % for a perfectly regular vibrato
    # with a 400 cents/s glide).
    full_cv_rate_percent = _cv_percent(fc_rate)
    full_cv_hoe_percent = _cv_percent(fc_hoe)
    full_cv_rhe_percent = _cv_percent(fc_rhe)

    if steady_run is not None:
        s0, s1 = steady_run
        steady_rate = rate_hz[s0:s1 + 1]
        steady_hoe = hoe_cents[s0:s1 + 1]
        steady_rhe = rhe_cents[s0:s1 + 1]
        _, st_rate_fc, st_hoe_fc = _full_cycle_series(cycle_center_time_s, cycle_time_s, hoe_cents, s0, s1)
        _, _, st_rhe_fc = _full_cycle_series(cycle_center_time_s, cycle_time_s, rhe_cents, s0, s1)
    else:
        steady_rate = np.array([], dtype=float)
        steady_hoe = np.array([], dtype=float)
        steady_rhe = np.array([], dtype=float)
        st_rate_fc = st_hoe_fc = st_rhe_fc = np.array([], dtype=float)

    steady_mean_rate_hz = _safe_nanmean(steady_rate)
    steady_mean_hoe_cents = _safe_nanmean(steady_hoe)
    steady_mean_rhe_cents = _safe_nanmean(steady_rhe)
    steady_cv_rate_percent = _cv_percent(st_rate_fc)
    steady_cv_hoe_percent = _cv_percent(st_hoe_fc)
    steady_cv_rhe_percent = _cv_percent(st_rhe_fc)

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
        cycle_time_s=cycle_time_s,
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
        extent_roughness_percent=extent_roughness,
        rate_roughness_percent=rate_roughness,
        options=opts,
    )

    if np.isfinite(full_vs_steady_hoe_delta_percent):
        if full_vs_steady_hoe_delta_percent > 10.0:
            interpretation_lines.append("Mean HoE in the steady core is more than 10 % above the full-note mean.")
        elif full_vs_steady_hoe_delta_percent < -10.0:
            interpretation_lines.append("Mean HoE in the steady core is more than 10 % below the full-note mean.")

    if np.isfinite(full_vs_steady_rate_delta_percent):
        if abs(full_vs_steady_rate_delta_percent) <= 5.0:
            interpretation_lines.append("Mean vibrato rate is within 5 % in the full note and the steady core.")
        else:
            interpretation_lines.append("Mean vibrato rate differs by more than 5 % between the full note and the steady core.")

    seen = set()
    qc_flags = [flag for flag in qc_flags if not (flag in seen or seen.add(flag))]
    if profile_label == "uncertain_short_excerpt":
        confidence = "not_available"
    else:
        confidence = "borderline" if "borderline_label" in qc_flags else "clear"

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
        full_cycle_time_s=fc_time,
        full_cycle_rate_hz=fc_rate,
        full_cycle_extent_cents=fc_hoe,
        n_full_cycles=n_full_cycles,
        extent_roughness_percent=extent_roughness,
        rate_roughness_percent=rate_roughness,
        profile_confidence=confidence,
        profile_text=PROFILE_LABEL_TEXT.get(profile_label, profile_label),
        options_used=dict(opts),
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
        # 2.2.0
        "Research_ProfileText": getattr(result, "profile_text", "not_available"),
        "Research_ProfileConfidence": getattr(result, "profile_confidence", "not_available"),
        "Research_NFullCycles": getattr(result, "n_full_cycles", np.nan),
        "Research_ExtentCycleToCycleVariation_%": getattr(result, "extent_roughness_percent", np.nan),
        "Research_RateCycleToCycleVariation_%": getattr(result, "rate_roughness_percent", np.nan),
        "Research_CV_Basis": "non_overlapping_full_cycles",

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
        "Research_OnsetTransitionHalfCycles": (
            2.0 * result.onset_transition_cycles if np.isfinite(result.onset_transition_cycles) else np.nan),
        "Research_OnsetRateSlope_Hz_per_s": result.onset_rate_slope_hz_per_s,
        "Research_OnsetHoESlope_cents_per_s": result.onset_hoe_slope_cents_per_s,
        "Research_OnsetRHESlope_cents_per_s": result.onset_rhe_slope_cents_per_s,

        "Research_HoE_Slope_cents_per_s": result.hoe_trend_summary.slope_per_s if result.hoe_trend_summary else np.nan,
        "Research_HoE_OnsetStrength": result.hoe_trend_summary.onset_strength if result.hoe_trend_summary else np.nan,
        "Research_HoE_ReleaseStrength": result.hoe_trend_summary.release_strength if result.hoe_trend_summary else np.nan,
        "Research_HoE_PlateauScore": result.hoe_trend_summary.plateau_score if result.hoe_trend_summary else np.nan,
        "Research_HoE_EarlyChange": getattr(result.hoe_trend_summary, "early_change", np.nan) if result.hoe_trend_summary else np.nan,
        "Research_HoE_LateChange": getattr(result.hoe_trend_summary, "late_change", np.nan) if result.hoe_trend_summary else np.nan,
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
        # One row per half-cycle. The "Cycle" names are kept for compatibility.
        "CycleIndex": result.cycle_index,
        "HalfCycleIndex": result.cycle_index,
        "CycleCenterTime_s": result.cycle_center_time_s,
        "HalfCycleCenterTime_s": result.cycle_center_time_s,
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
            "NumHalfCycles": getattr(ph, "n_half_cycles", int(round(2 * ph.n_cycles))),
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
            "EarlyChange": getattr(item, "early_change", np.nan),
            "LateChange": getattr(item, "late_change", np.nan),
            "PlateauScoreCentral": getattr(item, "plateau_score_mid", np.nan),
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
    """Descriptive wording for a label string (the label strings themselves are unchanged)."""
    value = str(value or "not_available")
    names = {"onset_transition": "onset transition", "steady_core": "steady core",
             "release_transition": "release transition", "pre_steady": "before steady core",
             "post_steady": "after steady core", "full_excerpt": "whole excerpt"}
    if value in names:
        return names[value]
    return PROFILE_LABEL_TEXT.get(value, value.replace("_", " "))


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
        "fragmented_behavior": "several steady stretches",
        "borderline_label": "label near a threshold",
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
            markersize=4.2,
            alpha=0.95,
            color="#e2e8f0",
            markerfacecolor="#e2e8f0",
            markeredgewidth=0.0,
            label="Half-cycle values",
            zorder=3,
        )

    sm = _smooth_cycle_series(
        _trend_input_series(y, summary.target_name if summary is not None else ""),
        window_cycles=int(options["trend_savgol_window_cycles"]),
        polyorder=int(options["trend_savgol_polyorder"]),
    )

    valid_sm = np.isfinite(t) & np.isfinite(sm)
    tt = t[valid_sm]
    yy = sm[valid_sm]

    trim = max(0, int(options.get("trend_trim_cycles", 0)))

    if trim > 0 and tt.size > (2 * trim + 3):
        ax.plot(tt[trim:-trim], yy[trim:-trim], linewidth=2.35, color="#f77f00", label="Smoothed trend", zorder=4)
        ax.plot(tt[:trim + 1], yy[:trim + 1], linewidth=1.25, linestyle="--", color="#94a3b8",
                label="Edge zone (not used)", zorder=2)
        ax.plot(tt[-trim - 1:], yy[-trim - 1:], linewidth=1.25, linestyle="--", color="#94a3b8", zorder=2)
    elif tt.size:
        ax.plot(tt, yy, linewidth=2.35, color="#f77f00", label="Smoothed trend", zorder=4)

    if summary is not None and np.isfinite(summary.core_median):
        ax.axhline(summary.core_median, linestyle="--", linewidth=1.3, alpha=0.95, color="#93c5fd",
                   label="Median of central 40 %", zorder=1)
        is_rate = str(summary.target_name).strip().lower().startswith("rate")
        tol_floor = float(options.get("plateau_tol_floor_rate_hz", 0.2)) if is_rate else 3.0
        tol = max(tol_floor, float(options["plateau_tol_ratio"]) * abs(summary.core_median))
        ax.axhspan(summary.core_median - tol, summary.core_median + tol, color="#93c5fd", alpha=0.10,
                   linewidth=0, label="Plateau tolerance", zorder=0)

    label_txt = summary.label if summary is not None else "N/A"
    _style_card_axis(
        ax,
        f"{title}: {_clean_label(label_txt)}",
        xlabel="Half-cycle centre time (s)",
        ylabel=ylabel,
    )
    if np.any(valid_obs):
        ax.set_ylim(0.0, 1.12 * float(np.max(y[valid_obs])))

    leg = ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.135), ncol=3)
    _style_legend(leg)


def plot_research_profile_panel(
    result: ResearchProfileResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Create the optional Research Profile figure.

    This page is separate from the default report. It uses the HoE/rHE
    research descriptors, which are not the extent shown in Final Analysis
    or Dynamics Analysis (stated once, in the figure footer).
    """
    # 2.2.0: the smoothing and the thresholds drawn are those of the analysis.
    plot_opts = dict(RESEARCH_PROFILE_DEFAULTS)
    plot_opts.update(getattr(result, "options_used", None) or {})

    base_name = os.path.basename(filename) if filename else (
        result.filename if result.filename else "Research Profile"
    )

    fig = plt.figure(figsize=(18.5, 12.2), facecolor="#07111f")
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.0],
        hspace=0.50,
        wspace=0.22,
    )

    fig.subplots_adjust(left=0.045, right=0.985, top=0.885, bottom=0.135)

    fig.text(0.5, 0.975, "VibratoScope - Research Profile Analysis", ha="center", va="top",
             fontsize=17, fontweight="bold", color="#edf4ff")
    fig.text(0.5, 0.943, str(base_name), ha="center", va="top", fontsize=11.5, color="#b7c9e6")

    badge_ax = fig.add_axes([0.815, 0.940, 0.155, 0.034])
    badge_ax.axis("off")
    _draw_research_badge(badge_ax, "Optional research module")

    fig.text(
        0.045, 0.012,
        "HoE and rHE are Research Profile descriptors (half-extent per half-cycle); they are not the Dynamic Extent or the Final Analysis extent. "
        "Labels are rule-based descriptions with heuristic thresholds.",
        ha="left", va="bottom", fontsize=8.6, color="#fbbf24",
    )

    palette = {
        "contour": "#cbd5e1",
        "vibrato": "#7aa2ff",
        "peak": "#ff6b6b",
        "trough": "#34d399",
        "hoe": "#22d3ee",
        "rhe": "#f77f00",
        "rate": "#e2e8f0",
        "steady": "#2dd4bf",
        "onset": "#ff6b6b",
        "release": "#c4a1ff",
    }

    n_half = int(np.asarray(result.cycle_center_time_s).size)
    if n_half == 0:
        ax = fig.add_subplot(gs[:, :])
        ax.set_facecolor("#0a1728")
        ax.axis("off")
        msg = "Too few vibrato cycles for a Research Profile.\n" + "\n".join(result.profile_reasoning[:2])
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=14, color="#edf4ff", transform=ax.transAxes)
        if save_path is None:
            save_path = "research_Profile_analysis.png"
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
        if show_figure:
            plt.show()
        else:
            plt.close(fig)
        return save_path

    tcyc = np.asarray(result.cycle_center_time_s, dtype=float)
    half_dt = 0.5 * np.asarray(result.cycle_time_s, dtype=float) if np.asarray(result.cycle_time_s).size == tcyc.size else np.zeros_like(tcyc)

    def below_legend(ax, ncol, y=-0.135):
        leg = ax.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)
        _style_legend(leg)

    # ------------------------------------------------------------------
    # Panel A: contour relative to the middle line, and extrema
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#0a1728")
    tu = np.asarray(result.times_uniform, dtype=float)
    ax1.plot(tu, result.centered_cents, color=palette["contour"], linewidth=1.2, alpha=0.95,
             label="F0 contour (unfiltered)", zorder=3)
    ax1.plot(tu, result.vibrato_component_cents, color=palette["vibrato"], linewidth=1.3, alpha=0.9,
             linestyle="--", label="Band-passed contour (detection only)", zorder=2)
    if result.peaks_idx.size:
        ax1.scatter(tu[result.peaks_idx], result.centered_cents[result.peaks_idx], s=24, color=palette["peak"],
                    edgecolor="white", linewidth=0.4, label="Peaks", zorder=5)
    if result.troughs_idx.size:
        ax1.scatter(tu[result.troughs_idx], result.centered_cents[result.troughs_idx], s=24, color=palette["trough"],
                    edgecolor="white", linewidth=0.4, label="Troughs", zorder=5)
    ax1.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
    if tu.size > 2:
        edge = min(0.5 / max(float(plot_opts.get("bandpass_low_hz", 2.0)), 0.5), 0.15 * float(tu[-1] - tu[0]))
        ax1.axvspan(float(tu[0]), float(tu[0]) + edge, color="#94a3b8", alpha=0.14, linewidth=0,
                    label="Filter edge zone", zorder=0)
        ax1.axvspan(float(tu[-1]) - edge, float(tu[-1]), color="#94a3b8", alpha=0.14, linewidth=0, zorder=0)
    _style_card_axis(ax1, "F0 contour and detected extrema", xlabel="Time (s)",
                     ylabel="Cents re. local middle line")
    # The y axis follows the vibrato: 1.3 x the largest excursion between the
    # first and last extremum (or the 99th percentile of the whole trace if
    # larger). A portamento outside the vibrato cannot flatten the display.
    cc = np.asarray(result.centered_cents, dtype=float)
    if result.extrema_idx.size >= 2 and np.any(np.isfinite(cc)):
        i0, i1 = int(result.extrema_idx[0]), int(result.extrema_idx[-1])
        inside = np.abs(cc[i0:i1 + 1])
        inside = inside[np.isfinite(inside)]
        if inside.size:
            lim = 1.3 * max(float(np.max(inside)), float(np.nanpercentile(np.abs(cc), 99.0)) / 1.3, 5.0)
            lim = min(lim, 3.0 * 1.3 * float(np.max(inside)) + 5.0)
            ax1.set_ylim(-lim, lim)
            if float(np.nanmax(np.abs(cc))) > lim:
                ax1.text(0.99, 0.02, "contour continues beyond the axis", transform=ax1.transAxes,
                         ha="right", va="bottom", fontsize=7.6, color="#b7c9e6")
    below_legend(ax1, 3)

    # ------------------------------------------------------------------
    # Panel B: HoE / rHE per half-cycle
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#0a1728")
    hoe = np.asarray(result.hoe_cents, dtype=float)
    rhe = np.asarray(result.rhe_cents, dtype=float)
    valid_hoe = np.isfinite(tcyc) & np.isfinite(hoe)
    valid_rhe = np.isfinite(tcyc) & np.isfinite(rhe)
    ax2.plot(tcyc[valid_hoe], hoe[valid_hoe], color=palette["hoe"], linewidth=2.2, marker="o", markersize=3.6,
             label="HoE (half peak-to-trough)", zorder=3)
    ax2.plot(tcyc[valid_rhe], rhe[valid_rhe], color=palette["rhe"], linewidth=1.5, linestyle="--", marker="s",
             markersize=4.4, markerfacecolor="none", label="rHE (re. middle line)", zorder=4)

    first_span = True
    for s, e in _contiguous_true_runs(result.steady_mask):
        ax2.axvspan(tcyc[s] - half_dt[s], tcyc[e] + half_dt[e], color=palette["steady"], alpha=0.22, linewidth=0,
                    label="Locally steady" if first_span else None, zorder=1)
        first_span = False
    if np.isfinite(result.onset_candidate_time_s):
        ax2.axvline(result.onset_candidate_time_s, color=palette["onset"], linestyle="--", linewidth=1.3,
                    label="Onset candidate", zorder=5)
    if np.isfinite(result.release_candidate_time_s):
        ax2.axvline(result.release_candidate_time_s, color=palette["release"], linestyle="--", linewidth=1.3,
                    label="Release candidate", zorder=5)
    _style_card_axis(ax2, "HoE and rHE per half-cycle", xlabel="Half-cycle centre time (s)",
                     ylabel="Half-extent (cents)")
    if np.any(valid_hoe):
        ax2.set_ylim(0.0, 1.12 * float(max(np.max(hoe[valid_hoe]), np.max(rhe[valid_rhe]) if np.any(valid_rhe) else 0.0)))
    below_legend(ax2, 3)

    # ------------------------------------------------------------------
    # Panel C: local CV and thresholds of the steadiness test
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#0a1728")
    series = [
        ("Rate", result.local_cv_rate_percent, palette["rate"], float(plot_opts["steady_max_cv_rate_percent"])),
        ("HoE (cycle mean)", result.local_cv_hoe_percent, palette["hoe"], float(plot_opts["steady_max_cv_hoe_percent"])),
        ("rHE", result.local_cv_rhe_percent, palette["rhe"], float(plot_opts["steady_max_cv_rhe_percent"])),
    ]
    ymax = 0.0
    for name, values, color, thr in series:
        values = np.asarray(values, dtype=float)
        ax3.plot(tcyc, values, color=color, linewidth=2.0, label=f"{name} (limit {thr:g} %)", zorder=3)
        ax3.axhline(thr, color=color, linewidth=1.0, linestyle=":", alpha=0.9, zorder=2)
        if np.any(np.isfinite(values)):
            ymax = max(ymax, float(np.nanmax(values)))
        ymax = max(ymax, thr)
    ax3.set_ylim(0.0, 1.15 * ymax)
    first_span = True
    for s, e in _contiguous_true_runs(result.steady_mask):
        ax3.axvspan(tcyc[s] - half_dt[s], tcyc[e] + half_dt[e], color=palette["steady"], alpha=0.22, linewidth=0,
                    label="Locally steady" if first_span else None, zorder=1)
        first_span = False
    win = int(plot_opts.get("steady_window_cycles", 5))
    _style_card_axis(ax3, f"Local CV over {win} half-cycles (dotted: steadiness limits)",
                     xlabel="Half-cycle centre time (s)", ylabel="Local CV (%)")
    below_legend(ax3, 2)

    # ------------------------------------------------------------------
    # Panels D, E: trends
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#0a1728")
    _plot_trend(ax4, result.cycle_center_time_s, result.hoe_cents, result.hoe_trend_summary,
                "HoE trend", "HoE (cents)", plot_opts)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#0a1728")
    _plot_trend(ax5, result.cycle_center_time_s, result.rhe_cents, result.rhe_trend_summary,
                "rHE trend", "rHE (cents)", plot_opts)

    # ------------------------------------------------------------------
    # Panel F: summary card
    # ------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#0a1728")
    ax6.axis("off")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)

    ax6.text(0.0, 1.0, "Research Profile summary", transform=ax6.transAxes, ha="left", va="top",
             fontsize=11.5, fontweight="bold", color="#edf4ff")

    confidence = getattr(result, "profile_confidence", "not_available")
    key_rows = [
        ["Profile", _clean_label(result.profile_label) + (" (borderline)" if confidence == "borderline" else "")],
        ["HoE trend", _clean_label(result.hoe_trend_label)],
        ["rHE trend", _clean_label(result.rhe_trend_label)],
        ["Rate trend", _clean_label(result.rate_trend_label)],
        ["Full cycles analysed", _fmt_plot_value(getattr(result, "n_full_cycles", np.nan), ".1f")],
        ["Mean rate", _fmt_plot_value(result.full_mean_rate_hz, ".2f", " Hz")],
        ["Mean HoE / rHE", f"{_fmt_plot_value(result.full_mean_hoe_cents, '.1f')} / {_fmt_plot_value(result.full_mean_rhe_cents, '.1f', ' cents')}"],
        ["CV rate / HoE (full cycles)", f"{_fmt_plot_value(result.full_cv_rate_percent, '.1f')} / {_fmt_plot_value(result.full_cv_hoe_percent, '.1f', ' %')}"],
        ["Cycle-to-cycle variation, rate / extent",
         f"{_fmt_plot_value(getattr(result, 'rate_roughness_percent', np.nan), '.1f')} / {_fmt_plot_value(getattr(result, 'extent_roughness_percent', np.nan), '.1f', ' %')}"],
        ["Steady-core mean HoE / rHE", f"{_fmt_plot_value(result.steady_mean_hoe_cents, '.1f')} / {_fmt_plot_value(result.steady_mean_rhe_cents, '.1f', ' cents')}"],
        ["Steady core minus full note, HoE", _fmt_plot_value(result.full_vs_steady_hoe_delta_percent, "+.1f", " %")],
    ]

    table_ax = ax6.inset_axes([0.0, 0.47, 1.0, 0.47])
    table_ax.axis("off")
    tbl = table_ax.table(cellText=key_rows, colLabels=["Measure", "Value"], loc="upper left", cellLoc="left",
                         colLoc="left", bbox=[0, 0, 1, 1], colWidths=[0.47, 0.53])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#365f8a")
        cell.set_linewidth(0.65)
        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(fontweight="bold", color="#edf4ff")
        else:
            cell.set_facecolor("#0b1a2e" if row % 2 == 1 else "#10243a")
            cell.set_text_props(color="#edf4ff", fontweight="bold" if col == 1 else "normal")

    qc_display = _format_qc_flags_for_plot(result.qc_flags)
    ax6.text(0.0, 0.445, f"QC flags: {qc_display}", transform=ax6.transAxes, ha="left", va="top",
             fontsize=8.2, color="#edf4ff")

    interpretation_lines = []
    if result.interpretation_lines:
        interpretation_lines.extend(result.interpretation_lines[:3])
    if result.profile_reasoning:
        interpretation_lines.extend(result.profile_reasoning[:2])
    interpretation_text = _wrap_bullets(interpretation_lines, width=78, max_bullets=5, max_lines=8) or "not available"
    ax6.text(0.0, 0.395, "Description", transform=ax6.transAxes, ha="left", va="top", fontsize=9.0,
             fontweight="bold", color="#edf4ff")
    ax6.text(0.0, 0.345, interpretation_text, transform=ax6.transAxes, ha="left", va="top", fontsize=8.1,
             color="#edf4ff", linespacing=1.18)

    phase_lines = []
    for ph in result.phases[:3]:
        phase_lines.append(
            f"{_clean_label(ph.name)}: {_fmt_plot_value(ph.n_cycles, '.1f')} cycles, "
            f"rate {_fmt_plot_value(ph.mean_rate_hz, '.2f', ' Hz')}, "
            f"HoE {_fmt_plot_value(ph.mean_hoe_cents, '.1f', ' cents')}"
        )
    phase_text = _wrap_bullets(phase_lines, width=78, max_bullets=3, max_lines=4) if phase_lines else "not available"
    ax6.text(0.0, 0.085, "Phases", transform=ax6.transAxes, ha="left", va="top", fontsize=9.0,
             fontweight="bold", color="#edf4ff")
    ax6.text(0.0, 0.035, phase_text, transform=ax6.transAxes, ha="left", va="top", fontsize=8.1,
             color="#edf4ff", linespacing=1.15)

    if save_path is None:
        save_path = "research_Profile_analysis.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path
