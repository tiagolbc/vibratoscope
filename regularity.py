# regularity.py

"""
Regularity analysis module for Vibrato Scope 2.0

This module adds a second analytical layer focused on nonlinear regularity,
recurrence structure, and complexity, inspired by the vibrato work of
Acosta Martínez and Daffern.

Main goals
----------
1. Build a vibrato time series in cents relative to the mean f0 of the note.
2. Resample the contour to a uniform 100 Hz grid.
3. Low-pass smooth the contour for regularity analysis.
4. Compute local vibrato rate / extent and local jitter / shimmer.
5. Compute Sample Entropy (Acosta-style configuration).
6. Reconstruct a phase space using time-delay embedding.
7. Build a recurrence matrix with adaptive epsilon targeting RR ~ 0.05.
8. Extract recurrence metrics such as determinism (DET) and mean diagonal line
   length (L).
9. Provide a preliminary regularity interpretation suitable for pedagogical
   and exploratory analysis.
10. Provide utilities for batch PCA and a dedicated regularity figure.

Notes
-----
- This module is intentionally independent from the cycle-by-cycle GUI logic.
  It works directly from the vibrato contour.
- It does NOT implement the Nestorova contour-modeling layer yet
  (e.g., onset-transition duration descriptors, logistic fitting or model-based contour-profile classification).
- The qualitative labels returned here are preliminary and heuristic.
  They are intended as an exploratory interpretation, not a diagnostic claim.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from scipy.interpolate import interp1d, PchipInterpolator
from scipy.signal import butter, filtfilt, find_peaks

from utils import make_uniform_time_grid, refine_extremum_parabolic, interpolate_local_quadratic


# ---------------------------------------------------------------------
# Default settings inspired by Acosta Martínez / Daffern
# ---------------------------------------------------------------------

REGULARITY_DEFAULTS: Dict[str, float] = {
    # Time-series preparation
    "resample_fs": 100.0,              # 100 Hz time series
    "lowpass_cutoff_hz": 20.0,         # Journal paper used 20 Hz
    "lowpass_order": 4,

    # Peak-based modulation extraction
    "min_rate_hz": 2.0,
    "max_rate_hz": 15.0,
    "min_extent_cents": 12.0,          # Journal paper used a lower bound around 12 cents
    "peak_prominence_cents": 12.0,

    # Sample Entropy
    "sampen_m": 3,                     # Journal paper
    "sampen_r": 0.1,                   # Journal / pilot paper
    "sampen_distance": "chebyshev",

    # Recurrence / embedding
    "embedding_dimension": 3,
    "embedding_delay": 4,
    "target_recurrence_rate": 0.05,
    "epsilon_step": 0.05,
    "lmin": 2,

    # Plotting
    "plot_phase_projection_dims": 2,   # 2D projection for the main figure
}


# ---------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------

@dataclass
class RegularityResult:
    # Base contour
    times_uniform: np.ndarray
    cents_raw_mean_centered: np.ndarray
    cents_regularized: np.ndarray
    mean_f0_hz: float

    # Local modulation parameters
    peak_indices: np.ndarray
    trough_indices: np.ndarray
    cycle_peak_indices: np.ndarray
    cycle_trough_indices: np.ndarray
    cycle_times_s: np.ndarray
    cycle_rates_hz: np.ndarray
    cycle_extents_cents: np.ndarray
    num_cycles: int

    # Vibrato-local variability
    jitter_local_percent: float
    shimmer_local_percent: float

    # Nonlinear analysis inputs
    contour_zscore: np.ndarray
    embedded: np.ndarray
    recurrence_matrix: np.ndarray
    epsilon: float
    recurrence_rate: float

    # Nonlinear metrics
    sample_entropy: float
    determinism: float
    line_length: float

    # Conventional / supporting metrics
    mean_rate_hz: float
    mean_extent_cents: float
    cv_rate_percent: float
    cv_extent_percent: float

    # Interpretation
    regularity_index: float
    regularity_label: str
    reliability_label: str
    notes: List[str]


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def _as_float_array(x) -> np.ndarray:
    """Convert input to a 1D float array."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _nan_interp_1d(x: np.ndarray) -> np.ndarray:
    """
    Linearly interpolate NaNs in a 1D array.
    Leading/trailing NaNs are filled using the nearest valid endpoint.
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


def _zscore(x: np.ndarray) -> np.ndarray:
    """Z-score with safe handling of flat signals."""
    x = _as_float_array(x)
    valid = np.isfinite(x)
    out = np.full_like(x, np.nan, dtype=float)
    if np.sum(valid) < 2:
        return out
    mu = np.nanmean(x[valid])
    sd = np.nanstd(x[valid], ddof=0)
    if sd <= 0:
        out[valid] = 0.0
        return out
    out[valid] = (x[valid] - mu) / sd
    return out


def _safe_mean(x: np.ndarray) -> float:
    x = _as_float_array(x)
    return float(np.nanmean(x)) if np.any(np.isfinite(x)) else np.nan


def _safe_std(x: np.ndarray, ddof: int = 1) -> float:
    x = _as_float_array(x)
    valid = x[np.isfinite(x)]
    if valid.size <= ddof:
        return np.nan
    return float(np.nanstd(valid, ddof=ddof))


# ---------------------------------------------------------------------
# Conversion and resampling
# ---------------------------------------------------------------------

def hz_to_cents_relative_to_mean_f0(pitch_hz: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Convert pitch to cents relative to the mean f0 of the note.

    This matches the Acosta / Daffern contour concept:
    vibrato[t] = 1200 * log2(f0[t] / mean_f0)

    Returns
    -------
    cents : np.ndarray
        Vibrato contour in cents relative to the note mean f0.
    mean_f0_hz : float
        Mean f0 used as reference.
    """
    pitch_hz = _as_float_array(pitch_hz)
    cents = np.full_like(pitch_hz, np.nan, dtype=float)

    valid = np.isfinite(pitch_hz) & (pitch_hz > 0)
    if not np.any(valid):
        return cents, np.nan

    mean_f0 = float(np.nanmean(pitch_hz[valid]))
    cents[valid] = 1200.0 * np.log2(pitch_hz[valid] / mean_f0)
    return cents, mean_f0


def resample_to_uniform_time(
    times: np.ndarray,
    values: np.ndarray,
    new_sr: float = 100.0,
    method: str = "linear",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Resample a contour to a uniform time grid.

    Supported methods:
    - linear
    - pchip
    - cubic

    Returns
    -------
    t_uniform, v_uniform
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

    # Remove duplicated time stamps
    unique_mask = np.ones_like(t, dtype=bool)
    unique_mask[1:] = np.diff(t) > 0
    t = t[unique_mask]
    v = v[unique_mask]

    if t.size < 2:
        return None, None

    t_min = float(t[0])
    t_max = float(t[-1])
    duration = t_max - t_min
    if duration <= 0:
        return None, None

    t_uniform = make_uniform_time_grid(t_min, t_max, new_sr)
    if t_uniform.size < 2:
        return None, None

    method = str(method).strip().lower()
    if method == "pchip":
        interpolator = PchipInterpolator(t, v, extrapolate=False)
        v_uniform = interpolator(t_uniform)
    elif method == "cubic":
        kind = "cubic" if t.size >= 4 else "linear"
        interpolator = interp1d(t, v, kind=kind, bounds_error=False, fill_value=np.nan)
        v_uniform = interpolator(t_uniform)
    else:
        interpolator = interp1d(t, v, kind="linear", bounds_error=False, fill_value=np.nan)
        v_uniform = interpolator(t_uniform)

    return t_uniform, np.asarray(v_uniform, dtype=float)


# ---------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------

def butter_lowpass(cutoff_hz: float, fs: float, order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth low-pass filter."""
    nyq = 0.5 * fs
    cutoff = float(cutoff_hz) / nyq
    cutoff = min(max(cutoff, 1e-6), 0.999999)
    b, a = butter(order, cutoff, btype="low", analog=False)
    return b, a


def lowpass_filter_contour(
    x: np.ndarray,
    fs: float = 100.0,
    cutoff_hz: float = 20.0,
    order: int = 4,
    preserve_nans: bool = True,
) -> np.ndarray:
    """
    Low-pass filter a contour while safely handling NaNs.
    """
    x = _as_float_array(x)
    if x.size < 3:
        return x.copy()

    nan_mask = ~np.isfinite(x)
    x_fill = _nan_interp_1d(x)

    try:
        b, a = butter_lowpass(cutoff_hz=cutoff_hz, fs=fs, order=order)
        padlen = 3 * (max(len(a), len(b)) - 1)
        if x_fill.size <= padlen:
            y = filtfilt(b, a, x_fill, method="gust")
        else:
            y = filtfilt(b, a, x_fill, padlen=padlen)
    except Exception:
        # Safe fallback: return interpolated signal unchanged
        y = x_fill.copy()

    if preserve_nans:
        y[nan_mask] = np.nan
    return y


# ---------------------------------------------------------------------
# Local cycle extraction for rate / extent / jitter / shimmer
# ---------------------------------------------------------------------

def detect_local_vibrato_cycles(
    times_uniform: np.ndarray,
    cents_contour: np.ndarray,
    fs: float = 100.0,
    min_rate_hz: float = 2.0,
    max_rate_hz: float = 15.0,
    peak_prominence_cents: float = 12.0,
    min_extent_cents: float = 12.0,
) -> Dict[str, np.ndarray]:
    """
    Detect local vibrato cycles from a cents contour.

    Strategy
    --------
    1. Detect peaks and troughs from the regularized contour.
    2. Build full cycles using a peak-trough-peak sequence when possible.
       This yields:
       - full-cycle period
       - full-cycle extent in cents

    Returns a dictionary containing:
    - peak_indices
    - trough_indices
    - cycle_peak_indices
    - cycle_trough_indices
    - cycle_times_s
    - cycle_rates_hz
    - cycle_extents_cents

    Notes
    -----
    The Acosta / Daffern work used `findpeaks`-style extraction and local
    thresholds to avoid tiny fluctuations. Here we follow the same logic
    with scipy.find_peaks and explicit min-rate / min-extent rules.
    """
    times_uniform = _as_float_array(times_uniform)
    cents_contour = _as_float_array(cents_contour)

    valid = np.isfinite(times_uniform) & np.isfinite(cents_contour)
    if np.sum(valid) < 5:
        return {
            "peak_indices": np.array([], dtype=int),
            "trough_indices": np.array([], dtype=int),
            "cycle_peak_indices": np.array([], dtype=int),
            "cycle_trough_indices": np.array([], dtype=int),
            "cycle_times_s": np.array([], dtype=float),
            "cycle_rates_hz": np.array([], dtype=float),
            "cycle_extents_cents": np.array([], dtype=float),
        }

    # Operate on the valid samples only
    t = times_uniform[valid]
    x = cents_contour[valid]

    # Distance between same-type extrema should roughly correspond to a full cycle
    # If max_rate = 15 Hz, full-cycle period min ~= 1/15 s
    min_peak_distance = max(1, int(round(fs / max_rate_hz)))

    peaks, _ = find_peaks(x, prominence=peak_prominence_cents, distance=min_peak_distance)
    troughs, _ = find_peaks(-x, prominence=peak_prominence_cents, distance=min_peak_distance)

    if peaks.size < 2 and troughs.size < 2:
        return {
            "peak_indices": peaks,
            "trough_indices": troughs,
            "cycle_peak_indices": np.array([], dtype=int),
            "cycle_trough_indices": np.array([], dtype=int),
            "cycle_times_s": np.array([], dtype=float),
            "cycle_rates_hz": np.array([], dtype=float),
            "cycle_extents_cents": np.array([], dtype=float),
        }

    cycle_peak_indices: List[int] = []
    cycle_trough_indices: List[int] = []
    cycle_times_s: List[float] = []
    cycle_rates_hz: List[float] = []
    cycle_extents_cents: List[float] = []

    # Build cycles from consecutive peaks with a trough between them
    for i in range(len(peaks) - 1):
        p1 = peaks[i]
        p2 = peaks[i + 1]

        troughs_between = troughs[(troughs > p1) & (troughs < p2)]
        if troughs_between.size == 0:
            continue

        # Use the deepest trough between peaks
        tr = troughs_between[np.argmin(x[troughs_between])]

        # Refine the two peaks and the intervening trough between samples.
        # This prevents an exactly periodic contour from acquiring artificial
        # cycle-to-cycle jitter solely from the 100 Hz integer grid.
        t_p1 = refine_extremum_parabolic(t, x, p1, kind="peak")
        t_p2 = refine_extremum_parabolic(t, x, p2, kind="peak")
        t_tr = refine_extremum_parabolic(t, x, tr, kind="trough")

        period_s = t_p2 - t_p1
        if not np.isfinite(period_s) or period_s <= 0:
            continue

        rate_hz = 1.0 / period_s
        if rate_hz < min_rate_hz or rate_hz > max_rate_hz:
            continue

        v_p1 = interpolate_local_quadratic(t, x, p1, t_p1)
        v_p2 = interpolate_local_quadratic(t, x, p2, t_p2)
        v_tr = interpolate_local_quadratic(t, x, tr, t_tr)
        if not (np.isfinite(v_p1) and np.isfinite(v_p2) and np.isfinite(v_tr)):
            continue

        # Half-extent for the full cycle: average of the two peak-to-trough
        # excursions, divided by two.
        extent_1 = v_p1 - v_tr
        extent_2 = v_p2 - v_tr
        extent_cents = 0.25 * (extent_1 + extent_2)

        if extent_cents < (min_extent_cents / 2.0):
            continue

        cycle_peak_indices.append(p1)
        cycle_trough_indices.append(tr)
        cycle_times_s.append(period_s)
        cycle_rates_hz.append(rate_hz)
        cycle_extents_cents.append(extent_cents)

    return {
        "peak_indices": peaks,
        "trough_indices": troughs,
        "cycle_peak_indices": np.asarray(cycle_peak_indices, dtype=int),
        "cycle_trough_indices": np.asarray(cycle_trough_indices, dtype=int),
        "cycle_times_s": np.asarray(cycle_times_s, dtype=float),
        "cycle_rates_hz": np.asarray(cycle_rates_hz, dtype=float),
        "cycle_extents_cents": np.asarray(cycle_extents_cents, dtype=float),
    }


def compute_vibrato_jitter_local(periods_s: np.ndarray) -> float:
    """
    Compute local vibrato jitter as the mean absolute cycle-to-cycle
    period difference divided by the mean period, in percent.

    This follows the same spirit as the local jitter logic discussed in the
    Acosta / Daffern framework.
    """
    periods_s = _as_float_array(periods_s)
    periods_s = periods_s[np.isfinite(periods_s) & (periods_s > 0)]
    if periods_s.size < 2:
        return np.nan

    diffs = np.abs(np.diff(periods_s))
    mean_period = np.mean(periods_s)
    if mean_period <= 0:
        return np.nan

    return float(np.mean(diffs) / mean_period * 100.0)


def compute_vibrato_shimmer_local(extents_cents: np.ndarray) -> float:
    """
    Compute local vibrato shimmer as the mean absolute cycle-to-cycle
    extent difference divided by the mean extent, in percent.
    """
    extents_cents = _as_float_array(extents_cents)
    extents_cents = extents_cents[np.isfinite(extents_cents) & (extents_cents > 0)]
    if extents_cents.size < 2:
        return np.nan

    diffs = np.abs(np.diff(extents_cents))
    mean_extent = np.mean(extents_cents)
    if mean_extent <= 0:
        return np.nan

    return float(np.mean(diffs) / mean_extent * 100.0)


def compute_cv_from_series(series: np.ndarray) -> float:
    """Coefficient of variation in percent."""
    series = _as_float_array(series)
    series = series[np.isfinite(series)]
    if series.size < 2:
        return np.nan

    mean_val = np.mean(series)
    if mean_val == 0:
        return np.nan

    return float(np.std(series, ddof=1) / mean_val * 100.0)


# ---------------------------------------------------------------------
# Sample entropy
# ---------------------------------------------------------------------

def sample_entropy_acosta(
    x: np.ndarray,
    m: int = 3,
    r: float = 0.1,
    distance: str = "chebyshev",
    normalize: bool = True,
) -> float:
    """
    Sample Entropy using an Acosta / Daffern-aligned configuration.

    Important difference relative to the earlier generic utility:
    - no extra bias correction term is applied here
    - this function is intended to more closely reflect the literature
      settings described in the papers

    Parameters
    ----------
    x : np.ndarray
        Input time series.
    m : int
        Embedding length.
    r : float
        Tolerance. If normalize=True, this is interpreted in z-scored space.
    distance : str
        Distance metric. "chebyshev" is the default used in the journal paper.
    normalize : bool
        If True, z-score the series before computing SampEn.

    Returns
    -------
    float
        Sample entropy, np.nan if insufficient data, np.inf if no matches.
    """
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size < (m + 2):
        return np.nan

    if normalize:
        sd = np.std(x, ddof=0)
        if sd <= 0:
            return np.nan
        x = (x - np.mean(x)) / sd

    if distance == "euclidean":
        def dist(a, b):
            return np.sqrt(np.sum((a - b) ** 2, axis=1))
    elif distance == "manhattan":
        def dist(a, b):
            return np.sum(np.abs(a - b), axis=1)
    else:
        # Chebyshev
        def dist(a, b):
            return np.max(np.abs(a - b), axis=1)

    def _phi(m_len: int) -> float:
        # Richman & Moorman (2000): the same N - m templates are used for
        # lengths m and m + 1 (VibratoScope 2.1.0; previously N - m_len + 1).
        patterns = np.array([x[i:i + m_len] for i in range(len(x) - m)], dtype=float)
        n_patterns = patterns.shape[0]
        if n_patterns < 2:
            return 0.0

        count = 0
        for i in range(n_patterns):
            d = dist(patterns, patterns[i])
            count += np.sum(d <= r) - 1  # exclude self-match

        denom = n_patterns * (n_patterns - 1)
        return count / denom if denom > 0 else 0.0

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    if phi_m <= 0 or phi_m1 <= 0:
        return np.inf

    return float(-np.log(phi_m1 / phi_m))


# ---------------------------------------------------------------------
# Embedding and recurrence
# ---------------------------------------------------------------------

def phase_space_embedding(x: np.ndarray, dimension: int = 3, delay: int = 4) -> np.ndarray:
    """
    Time-delay embedding of a 1D signal.

    Returns an array of shape (n_vectors, dimension).
    """
    x = _as_float_array(x)
    x = x[np.isfinite(x)]

    if dimension < 1 or delay < 1:
        raise ValueError("dimension and delay must both be >= 1")

    n_vectors = len(x) - (dimension - 1) * delay
    if n_vectors <= 0:
        return np.empty((0, dimension), dtype=float)

    return np.column_stack([x[i:i + n_vectors] for i in range(0, dimension * delay, delay)])


def pairwise_distances(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """
    Compute a full pairwise distance matrix.

    Metrics:
    - euclidean
    - chebyshev
    - manhattan
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        return np.empty((0, 0), dtype=float)

    diff = X[:, None, :] - X[None, :, :]

    metric = str(metric).strip().lower()
    if metric == "chebyshev":
        D = np.max(np.abs(diff), axis=2)
    elif metric == "manhattan":
        D = np.sum(np.abs(diff), axis=2)
    else:
        D = np.sqrt(np.sum(diff ** 2, axis=2))

    return D


def recurrence_rate_from_matrix(R: np.ndarray, exclude_diagonal: bool = True) -> float:
    """
    Compute recurrence rate from a boolean recurrence matrix.
    """
    if R.size == 0:
        return np.nan

    R = np.asarray(R, dtype=bool)
    n = R.shape[0]
    if n < 2:
        return np.nan

    if exclude_diagonal:
        mask = ~np.eye(n, dtype=bool)
        denom = np.sum(mask)
        if denom == 0:
            return np.nan
        return float(np.sum(R & mask) / denom)

    return float(np.mean(R))


def adaptive_recurrence_matrix(
    embedded: np.ndarray,
    target_rr: float = 0.05,
    epsilon_step: float = 0.05,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, float, float]:
    """
    Build a recurrence matrix using an adaptive epsilon chosen to
    approximate a target recurrence rate.

    Strategy
    --------
    1. Compute pairwise distances in the embedded space.
    2. Search epsilon in fixed steps.
    3. Select the epsilon whose off-diagonal recurrence rate is
       closest to the target.

    Returns
    -------
    R : np.ndarray
        Boolean recurrence matrix.
    epsilon : float
        Selected threshold.
    rr : float
        Achieved recurrence rate.
    """
    if embedded.size == 0 or embedded.shape[0] < 2:
        return np.empty((0, 0), dtype=bool), np.nan, np.nan

    D = pairwise_distances(embedded, metric=metric)
    n = D.shape[0]

    mask_offdiag = ~np.eye(n, dtype=bool)
    D_offdiag = D[mask_offdiag]
    if D_offdiag.size == 0:
        return np.empty((0, 0), dtype=bool), np.nan, np.nan

    max_dist = float(np.nanmax(D_offdiag))
    if not np.isfinite(max_dist) or max_dist <= 0:
        return np.zeros_like(D, dtype=bool), 0.0, 0.0

    eps_values = np.arange(epsilon_step, max_dist + epsilon_step, epsilon_step)
    if eps_values.size == 0:
        eps_values = np.array([epsilon_step], dtype=float)

    best_eps = eps_values[0]
    best_rr = np.nan
    best_diff = np.inf

    for eps in eps_values:
        R_test = D <= eps
        rr_test = recurrence_rate_from_matrix(R_test, exclude_diagonal=True)
        if not np.isfinite(rr_test):
            continue
        diff = abs(rr_test - target_rr)
        if diff < best_diff:
            best_diff = diff
            best_eps = float(eps)
            best_rr = float(rr_test)

    R = D <= best_eps
    return R.astype(bool), best_eps, best_rr


def _extract_diagonal_line_lengths_upper_triangle(R: np.ndarray, lmin: int = 2) -> np.ndarray:
    """
    Extract diagonal line lengths from the upper triangle of a recurrence matrix,
    excluding the line of identity.

    This avoids double-counting mirrored diagonals.
    """
    R = np.asarray(R, dtype=bool)
    n = R.shape[0]
    if n < 2:
        return np.array([], dtype=int)

    lengths: List[int] = []

    for k in range(1, n):
        diag = np.diag(R, k=k).astype(int)
        if diag.size == 0:
            continue

        run_len = 0
        for value in diag:
            if value == 1:
                run_len += 1
            else:
                if run_len >= lmin:
                    lengths.append(run_len)
                run_len = 0
        if run_len >= lmin:
            lengths.append(run_len)

    return np.asarray(lengths, dtype=int)


def compute_rqa_metrics(R: np.ndarray, lmin: int = 2) -> Dict[str, float]:
    """
    Compute basic recurrence quantification metrics.

    Metrics returned
    ----------------
    recurrence_rate
    determinism
    line_length

    Definitions
    -----------
    - DET: proportion of recurrent points belonging to diagonal lines
      of length >= lmin.
    - L: mean diagonal line length.
    """
    R = np.asarray(R, dtype=bool)
    if R.size == 0 or R.shape[0] < 2:
        return {
            "recurrence_rate": np.nan,
            "determinism": np.nan,
            "line_length": np.nan,
        }

    n = R.shape[0]
    offdiag_mask = ~np.eye(n, dtype=bool)
    rr = recurrence_rate_from_matrix(R, exclude_diagonal=True)

    # Count recurrent points in the upper triangle only for unique line extraction
    recurrent_points_upper = np.sum(np.triu(R, k=1))
    if recurrent_points_upper == 0:
        return {
            "recurrence_rate": rr,
            "determinism": 0.0,
            "line_length": 0.0,
        }

    diag_lengths = _extract_diagonal_line_lengths_upper_triangle(R, lmin=lmin)
    if diag_lengths.size == 0:
        return {
            "recurrence_rate": rr,
            "determinism": 0.0,
            "line_length": 0.0,
        }

    recurrent_points_in_lines = int(np.sum(diag_lengths))
    det = recurrent_points_in_lines / recurrent_points_upper if recurrent_points_upper > 0 else np.nan
    L = float(np.mean(diag_lengths)) if diag_lengths.size > 0 else np.nan

    return {
        "recurrence_rate": rr,
        "determinism": float(det),
        "line_length": L,
    }


# ---------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------

def assess_reliability(
    num_cycles: int,
    n_samples: int,
    sample_entropy: float,
    determinism: float,
) -> str:
    """
    Basic reliability label for the regularity analysis.
    """
    if n_samples < 40:
        return "very_low"
    if num_cycles < 5:
        return "low"
    if not np.isfinite(sample_entropy) or not np.isfinite(determinism):
        return "low"
    if num_cycles < 7:
        return "moderate"
    return "good"


def compute_preliminary_regularity_index(
    det: float,
    line_length: float,
    sampen: float,
    cv_rate: float,
    cv_extent: float,
    jitter_local: float,
    shimmer_local: float,
) -> float:
    """
    Compute a preliminary 0-100 regularity index.

    This is NOT a literal reproduction of the published PCA model.
    It is a transparent heuristic that follows the same qualitative direction:
    - higher DET and higher L push regularity upward
    - higher SampEn pushes regularity downward
    - higher cycle-to-cycle variability pushes regularity downward

    The exact weights here are intentionally modest and interpretable.
    """
    # Normalize to bounded ranges for a stable 0-100 index
    det_term = np.clip(det, 0.0, 1.0)

    # Line length often ranges from ~3 to >10 in the papers, with much larger
    # values for synthetic controls. Saturate softly around 12.
    L_term = np.clip(line_length / 12.0, 0.0, 1.0)

    # Sample entropy values around ~0.3-0.9 are common in regular notes,
    # while much higher values reflect stronger complexity.
    sampen_term = 1.0 - np.clip(sampen / 2.0, 0.0, 1.0) if np.isfinite(sampen) else 0.0

    cv_rate_term = 1.0 - np.clip(cv_rate / 25.0, 0.0, 1.0) if np.isfinite(cv_rate) else 0.0
    cv_extent_term = 1.0 - np.clip(cv_extent / 50.0, 0.0, 1.0) if np.isfinite(cv_extent) else 0.0
    jitter_term = 1.0 - np.clip(jitter_local / 20.0, 0.0, 1.0) if np.isfinite(jitter_local) else 0.0
    shimmer_term = 1.0 - np.clip(shimmer_local / 50.0, 0.0, 1.0) if np.isfinite(shimmer_local) else 0.0

    score = (
        0.35 * det_term +
        0.20 * L_term +
        0.20 * sampen_term +
        0.10 * cv_rate_term +
        0.05 * cv_extent_term +
        0.05 * jitter_term +
        0.05 * shimmer_term
    )

    return float(np.clip(score * 100.0, 0.0, 100.0))


def classify_regularity(
    det: float,
    line_length: float,
    sampen: float,
    num_cycles: int,
) -> str:
    """
    Preliminary qualitative regularity label.

    These thresholds are intentionally conservative and guided by the
    broad patterns shown in the papers:
    - more regular notes tend to have high DET, longer diagonal lines,
      and lower SampEn
    - more irregular notes tend to show the opposite
    """
    if num_cycles < 5:
        return "Insufficient data"

    if np.isfinite(det) and np.isfinite(line_length) and np.isfinite(sampen):
        if det >= 0.94 and line_length >= 8.0 and sampen <= 0.50:
            return "Highly regular / quasi-periodic"
        if det >= 0.90 and line_length >= 5.0 and sampen <= 0.95:
            return "Moderately regular"
        if det < 0.85 or line_length < 4.0 or sampen > 1.20:
            return "Irregular / complex"
        return "Mixed or transition-rich"

    return "Undetermined"


# ---------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------

def analyze_vibrato_regularity(
    times: np.ndarray,
    pitch_hz: np.ndarray,
    resample_method: str = "linear",
    resample_fs: float = 100.0,
    lowpass_cutoff_hz: float = 20.0,
    lowpass_order: int = 4,
    min_rate_hz: float = 2.0,
    max_rate_hz: float = 15.0,
    peak_prominence_cents: float = 12.0,
    min_extent_cents: float = 12.0,
    sampen_m: int = 3,
    sampen_r: float = 0.1,
    sampen_distance: str = "chebyshev",
    embedding_dimension: int = 3,
    embedding_delay: int = 4,
    target_recurrence_rate: float = 0.05,
    epsilon_step: float = 0.05,
    lmin: int = 2,
) -> RegularityResult:
    """
    End-to-end regularity analysis from a pitch contour.

    Pipeline
    --------
    1. Convert pitch to cents relative to mean f0.
    2. Resample to a uniform 100 Hz grid.
    3. Low-pass filter the contour for regularity analysis.
    4. Extract local full-cycle rate and extent.
    5. Compute local jitter and shimmer.
    6. Compute Sample Entropy.
    7. Z-score the regularized contour and build phase-space embedding.
    8. Compute recurrence matrix with adaptive epsilon.
    9. Extract DET and L.
    10. Compute a preliminary regularity score and label.
    """
    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)

    if times.size != pitch_hz.size:
        raise ValueError("times and pitch_hz must have the same length")

    cents_raw, mean_f0_hz = hz_to_cents_relative_to_mean_f0(pitch_hz)
    t_uniform, cents_uniform = resample_to_uniform_time(
        times,
        cents_raw,
        new_sr=resample_fs,
        method=resample_method,
    )

    if t_uniform is None or cents_uniform is None or len(t_uniform) < 5:
        raise ValueError("Failed to create a valid uniformly sampled regularity contour.")

    cents_regularized = lowpass_filter_contour(
        cents_uniform,
        fs=resample_fs,
        cutoff_hz=lowpass_cutoff_hz,
        order=lowpass_order,
        preserve_nans=True,
    )

    cycle_data = detect_local_vibrato_cycles(
        t_uniform,
        cents_regularized,
        fs=resample_fs,
        min_rate_hz=min_rate_hz,
        max_rate_hz=max_rate_hz,
        peak_prominence_cents=peak_prominence_cents,
        min_extent_cents=min_extent_cents,
    )

    cycle_times_s = cycle_data["cycle_times_s"]
    cycle_rates_hz = cycle_data["cycle_rates_hz"]
    cycle_extents_cents = cycle_data["cycle_extents_cents"]

    jitter_local = compute_vibrato_jitter_local(cycle_times_s)
    shimmer_local = compute_vibrato_shimmer_local(cycle_extents_cents)

    cv_rate = compute_cv_from_series(cycle_rates_hz)
    cv_extent = compute_cv_from_series(cycle_extents_cents)

    sampen = sample_entropy_acosta(
        cents_regularized,
        m=sampen_m,
        r=sampen_r,
        distance=sampen_distance,
        normalize=True,
    )

    contour_z = _zscore(cents_regularized)
    contour_z_valid = contour_z[np.isfinite(contour_z)]

    embedded = phase_space_embedding(
        contour_z_valid,
        dimension=embedding_dimension,
        delay=embedding_delay,
    )

    R, epsilon, rr = adaptive_recurrence_matrix(
        embedded,
        target_rr=target_recurrence_rate,
        epsilon_step=epsilon_step,
        metric="euclidean",
    )

    rqa = compute_rqa_metrics(R, lmin=lmin)
    det = rqa["determinism"]
    line_length = rqa["line_length"]

    mean_rate = _safe_mean(cycle_rates_hz)
    mean_extent = _safe_mean(cycle_extents_cents)

    regularity_index = compute_preliminary_regularity_index(
        det=det,
        line_length=line_length,
        sampen=sampen,
        cv_rate=cv_rate,
        cv_extent=cv_extent,
        jitter_local=jitter_local,
        shimmer_local=shimmer_local,
    )

    regularity_label = classify_regularity(
        det=det,
        line_length=line_length,
        sampen=sampen,
        num_cycles=int(len(cycle_times_s)),
    )

    reliability_label = assess_reliability(
        num_cycles=int(len(cycle_times_s)),
        n_samples=int(len(contour_z_valid)),
        sample_entropy=sampen,
        determinism=det,
    )

    notes: List[str] = []
    if len(cycle_times_s) < 5:
        notes.append("Fewer than 5 cycles were found; interpret regularity cautiously.")
    if np.isfinite(det) and det > 0.98:
        notes.append("Very high DET may partly reflect smooth waveform structure.")
    if np.isfinite(sampen) and sampen > 1.5:
        notes.append("High Sample Entropy suggests strong complexity or instability.")
    if np.isfinite(cv_extent) and cv_extent > 40:
        notes.append("Extent variability is relatively high across cycles.")

    return RegularityResult(
        times_uniform=t_uniform,
        cents_raw_mean_centered=cents_uniform,
        cents_regularized=cents_regularized,
        mean_f0_hz=mean_f0_hz,

        peak_indices=cycle_data["peak_indices"],
        trough_indices=cycle_data["trough_indices"],
        cycle_peak_indices=cycle_data["cycle_peak_indices"],
        cycle_trough_indices=cycle_data["cycle_trough_indices"],
        cycle_times_s=cycle_times_s,
        cycle_rates_hz=cycle_rates_hz,
        cycle_extents_cents=cycle_extents_cents,
        num_cycles=int(len(cycle_times_s)),

        jitter_local_percent=jitter_local,
        shimmer_local_percent=shimmer_local,

        contour_zscore=contour_z_valid,
        embedded=embedded,
        recurrence_matrix=R,
        epsilon=epsilon,
        recurrence_rate=rr,

        sample_entropy=sampen,
        determinism=det,
        line_length=line_length,

        mean_rate_hz=mean_rate,
        mean_extent_cents=mean_extent,
        cv_rate_percent=cv_rate,
        cv_extent_percent=cv_extent,

        regularity_index=regularity_index,
        regularity_label=regularity_label,
        reliability_label=reliability_label,
        notes=notes,
    )


# ---------------------------------------------------------------------
# Batch-friendly feature export
# ---------------------------------------------------------------------

def regularity_result_to_dict(result: RegularityResult) -> Dict[str, float]:
    """
    Flatten a RegularityResult into a CSV-friendly dictionary.

    Backward-compatible keys are preserved, but clearer aliases are added
    so the output explicitly identifies this layer as nonlinear/cycle-domain
    regularity.
    """
    return {
        "Regularity_MeanF0_Hz": result.mean_f0_hz,
        "Regularity_NumCycles": result.num_cycles,

        # Backward-compatible names
        "Regularity_MeanRate_Hz": result.mean_rate_hz,
        "Regularity_MeanExtent_cents": result.mean_extent_cents,
        "Regularity_Jitter_Local_%": result.jitter_local_percent,
        "Regularity_Shimmer_Local_%": result.shimmer_local_percent,
        "Regularity_CV_Rate_%": result.cv_rate_percent,
        "Regularity_CV_Extent_%": result.cv_extent_percent,
        "Regularity_SampEn": result.sample_entropy,
        "Regularity_DET": result.determinism,
        "Regularity_L": result.line_length,
        "Regularity_RR": result.recurrence_rate,
        "Regularity_Epsilon": result.epsilon,
        "Regularity_Index": result.regularity_index,
        "Regularity_Label": result.regularity_label,
        "Regularity_Reliability": result.reliability_label,

        # Clearer nonlinear/cycle-domain aliases
        "NonlinearRegularity_Index": result.regularity_index,
        "NonlinearRegularity_Label": result.regularity_label,
        "NonlinearRegularity_Reliability": result.reliability_label,
        "NonlinearRegularity_MeanCycleRate_Hz": result.mean_rate_hz,
        "NonlinearRegularity_MeanCycleHalfExtent_cents": result.mean_extent_cents,
        "NonlinearRegularity_CycleJitter_Local_%": result.jitter_local_percent,
        "NonlinearRegularity_CycleShimmer_Local_%": result.shimmer_local_percent,
        "NonlinearRegularity_CycleCVRate_%": result.cv_rate_percent,
        "NonlinearRegularity_CycleCVHalfExtent_%": result.cv_extent_percent,
        "NonlinearRegularity_SampEn": result.sample_entropy,
        "NonlinearRegularity_DET": result.determinism,
        "NonlinearRegularity_L": result.line_length,
        "NonlinearRegularity_RR": result.recurrence_rate,

        # Half-extent wording aliases for consistency with the rest of the app
        "Regularity_MeanHalfExtent_cents": result.mean_extent_cents,
        "Regularity_CV_HalfExtent_%": result.cv_extent_percent,
        "Regularity_CV_NonlinearCycleRate_%": result.cv_rate_percent,
        "Regularity_CV_NonlinearCycleHalfExtent_%": result.cv_extent_percent,
    }


# ---------------------------------------------------------------------
# PCA for batch analysis
# ---------------------------------------------------------------------

def fit_batch_regularity_pca(
    df_features: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Fit a PCA model on batch regularity features using SVD.

    This is the appropriate place for PCA, because PCA requires
    multiple samples. It should be used in batch mode or in a
    multi-region dataset, not as the main classifier for one note.

    Default feature set mirrors the journal paper:
    rate, extent, jitter, shimmer, SampEn, DET, L
    """
    if feature_columns is None:
        feature_columns = [
            "Regularity_MeanRate_Hz",
            "Regularity_MeanExtent_cents",
            "Regularity_Jitter_Local_%",
            "Regularity_Shimmer_Local_%",
            "Regularity_SampEn",
            "Regularity_DET",
            "Regularity_L",
        ]

    X = df_features[feature_columns].astype(float).copy()
    valid_rows = np.all(np.isfinite(X.values), axis=1)
    X_valid = X.loc[valid_rows].values

    if X_valid.shape[0] < 2:
        raise ValueError("At least two valid samples are required to fit batch PCA.")

    # Z-score
    mu = np.mean(X_valid, axis=0)
    sd = np.std(X_valid, axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z = (X_valid - mu) / sd

    # PCA via SVD
    U, S, VT = np.linalg.svd(Z, full_matrices=False)
    loadings = VT.T
    # 2.1.0: deterministic sign. SVD returns each component with an
    # arbitrary sign, so PC scores could flip between batches or library
    # versions. The loading with the largest absolute value is made
    # positive (the convention of scikit-learn's svd_flip on components).
    signs = np.sign(loadings[np.argmax(np.abs(loadings), axis=0), np.arange(loadings.shape[1])])
    signs[signs == 0] = 1.0
    loadings = loadings * signs
    scores = Z @ loadings
    explained_variance = (S ** 2) / (Z.shape[0] - 1)
    explained_variance_ratio = explained_variance / np.sum(explained_variance)

    df_scores = df_features.copy()
    for i in range(scores.shape[1]):
        col = f"Regularity_PC{i + 1}"
        df_scores[col] = np.nan
        df_scores.loc[valid_rows, col] = scores[:, i]

    return {
        "feature_columns": feature_columns,
        "mean_": mu,
        "scale_": sd,
        "loadings": loadings,
        "scores_df": df_scores,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_variance_ratio,
    }




# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

_REG_PAL = {
    "pitch": "#94a3b8",
    "regularized": "#fb7185",
    "rate": "#f59e0b",
    "extent": "#22d3ee",
    "det": "#8b5cf6",
    "line": "#f59e0b",
    "sampen": "#2dd4bf",
    "jitter": "#a78bfa",
    "shimmer": "#ef4444",
    "cv": "#60a5fa",
    "grid": "#35506d",
    "text": "#edf4ff",
    "muted": "#b7c9e6",
    "axis_bg": "#0a1728",
    "card": "#0d1b2f",
    "card_alt": "#10243a",
    "border": "#365f8a",
}


def _add_gradient_background(ax, color_top="#0a1728", color_bottom="#0d1b2f"):
    """Add a dark VibratoScope gradient background to a Matplotlib axis."""
    cmap = LinearSegmentedColormap.from_list(
        "regularity_dark_panel_grad",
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
        alpha=1.0,
        zorder=0,
    )


def _style_card_axis(ax, title="", xlabel="", ylabel=""):
    """Apply VibratoScope dark styling to regularity panels."""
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
    """Style legend boxes consistently with the dark VibratoScope plots."""
    if leg is None:
        return

    frame = leg.get_frame()
    frame.set_facecolor("#0d1d31")
    frame.set_edgecolor("#3a638d")
    frame.set_alpha(0.94)

    for text in leg.get_texts():
        text.set_color("#edf4ff")

def _fmt_plot_value(value, fmt=".2f", na="N/A"):
    """Safe numeric formatter for plot labels."""
    try:
        value = float(value)
        if not np.isfinite(value):
            return na
        return format(value, fmt)
    except Exception:
        return na


def _normalise_for_bar(value, cap, inverse=False):
    """
    Normalize a metric to 0-100 for plotting only.

    This does not alter exported values or calculations.
    It only avoids mixing DET, SampEn, L, CV and perturbation values
    on incomparable raw scales in the same bar chart.
    """
    try:
        value = float(value)
        if not np.isfinite(value):
            return np.nan
    except Exception:
        return np.nan

    if inverse:
        score = 100.0 * (1.0 - np.clip(value / max(cap, 1e-12), 0.0, 1.0))
    else:
        score = 100.0 * np.clip(value / max(cap, 1e-12), 0.0, 1.0)

    return float(np.clip(score, 0.0, 100.0))


def _draw_score_gauge(ax, value, label="Nonlinear Regularity Index"):
    """Draw a compact 0-100 nonlinear regularity gauge."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.00,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#edf4ff",
    )

    if value is None:
        value = np.nan

    try:
        value = float(value)
    except Exception:
        value = np.nan

    gauge_ax = ax.inset_axes([0.00, 0.48, 1.00, 0.27])
    gauge_ax.axis("off")
    gauge_ax.set_xlim(0, 1)
    gauge_ax.set_ylim(0, 1)

    gauge_cmap = LinearSegmentedColormap.from_list(
        "regularity_gauge_clean",
        ["#ef4444", "#f59e0b", "#10b981"],
    )
    grad = np.linspace(0, 1, 256).reshape(1, 256)

    gauge_ax.imshow(
        grad,
        extent=(0, 1, 0.28, 0.78),
        aspect="auto",
        cmap=gauge_cmap,
        alpha=0.92,
        interpolation="bicubic",
    )

    if np.isfinite(value):
        value = float(np.clip(value, 0.0, 100.0))
        xm = value / 100.0

        gauge_ax.axvline(
            xm,
            ymin=0.08,
            ymax=0.96,
            color="#edf4ff",
            linewidth=2.2,
        )

        gauge_ax.text(
            xm,
            1.02,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#edf4ff",
            transform=gauge_ax.transAxes,
        )
    else:
        gauge_ax.text(
            0.5,
            0.95,
            "N/A",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#b7c9e6",
            transform=gauge_ax.transAxes,
        )

    ax.text(
        0.00,
        0.37,
        "less regular",
        ha="left",
        va="top",
        fontsize=7.0,
        color="#b7c9e6",
        transform=ax.transAxes,
    )

    ax.text(
        1.00,
        0.37,
        "more regular",
        ha="right",
        va="top",
        fontsize=7.0,
        color="#b7c9e6",
        transform=ax.transAxes,
    )


def _draw_small_note(ax, text, x=0.03, y=0.96, fontsize=7.4):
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


def _wrap_bullets(lines, width=68, max_bullets=3, max_lines=7):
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


def plot_regularity_analysis(
    result: RegularityResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Create a dedicated nonlinear regularity analysis figure.

    This page is intentionally limited to nonlinear/cycle-domain regularity.
    Dynamic onset, offset, AM/FM, phase-slip, and integrated regularity are
    handled in the other report pages.
    """
    base_name = os.path.basename(filename) if filename else "Regularity Analysis"

    fig = plt.figure(figsize=(18.5, 11.4), facecolor="#07111f")
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.05],
        hspace=0.36,
        wspace=0.22,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.065)

    fig.suptitle(
        f"VibratoScope - Nonlinear Regularity Analysis\n{base_name}",
        fontsize=16,
        fontweight="bold",
        color="#edf4ff",
        y=0.965,
    )

    # ------------------------------------------------------------
    # Panel 1: mean-centered and regularized contour
    # ------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _add_gradient_background(ax1, "#ffffff", "#f5fbff")

    valid_raw = np.isfinite(result.times_uniform) & np.isfinite(result.cents_raw_mean_centered)
    valid_reg = np.isfinite(result.times_uniform) & np.isfinite(result.cents_regularized)

    if np.any(valid_raw):
        ax1.plot(
            result.times_uniform[valid_raw],
            result.cents_raw_mean_centered[valid_raw],
            label="Mean-centered contour",
            linewidth=1.20,
            color=_REG_PAL["pitch"],
            alpha=0.52,
            zorder=2,
        )

    if np.any(valid_reg):
        ax1.plot(
            result.times_uniform[valid_reg],
            result.cents_regularized[valid_reg],
            label="Regularized contour",
            linewidth=2.25,
            color=_REG_PAL["regularized"],
            alpha=0.94,
            zorder=3,
        )

    ax1.axhline(
        0,
        color="#94a3b8",
        linewidth=0.9,
        linestyle="--",
        alpha=0.65,
        zorder=1,
    )

    if result.peak_indices.size > 0:
        idx = result.peak_indices
        idx = idx[(idx >= 0) & (idx < len(result.times_uniform))]
        if idx.size > 0:
            ax1.scatter(
                result.times_uniform[idx],
                result.cents_regularized[idx],
                color="#ef4444",
                edgecolor="white",
                linewidth=0.45,
                s=28,
                zorder=4,
                label="Peaks",
            )

    if result.trough_indices.size > 0:
        idx = result.trough_indices
        idx = idx[(idx >= 0) & (idx < len(result.times_uniform))]
        if idx.size > 0:
            ax1.scatter(
                result.times_uniform[idx],
                result.cents_regularized[idx],
                color="#10b981",
                edgecolor="white",
                linewidth=0.45,
                s=28,
                zorder=4,
                label="Troughs",
            )

    _style_card_axis(
        ax1,
        "Mean-centered and regularized vibrato contour",
        xlabel="Time (s)",
        ylabel="Cents relative to mean F0",
    )
    leg1 = ax1.legend(fontsize=7.4, loc="lower right")
    _style_legend(leg1)

    # ------------------------------------------------------------
    # Panel 2: phase-space projection
    # ------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _add_gradient_background(ax2, "#ffffff", "#f8f7ff")

    if (
        result.embedded is not None
        and result.embedded.ndim == 2
        and result.embedded.shape[0] > 1
        and result.embedded.shape[1] >= 2
    ):
        x0 = result.embedded[:, 0]
        x1 = result.embedded[:, 1]
        valid = np.isfinite(x0) & np.isfinite(x1)

        if np.sum(valid) > 1:
            xv = x0[valid]
            yv = x1[valid]
            time_idx = np.linspace(0, 1, len(xv))
            cmap = plt.get_cmap("viridis")

            for i in range(len(xv) - 1):
                ax2.plot(
                    xv[i:i + 2],
                    yv[i:i + 2],
                    color=cmap(time_idx[i]),
                    linewidth=1.35,
                    alpha=0.78,
                    zorder=3,
                )

            ax2.scatter(
                xv[0],
                yv[0],
                color="#16a34a",
                s=54,
                marker="^",
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
                label="Start",
            )
            ax2.scatter(
                xv[-1],
                yv[-1],
                color="#ef4444",
                s=54,
                marker="v",
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
                label="End",
            )

            leg2 = ax2.legend(fontsize=7.4, loc="upper right")
            _style_legend(leg2)
        else:
            ax2.text(
                0.5,
                0.5,
                "Insufficient embedded points",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                color="#64748b",
                fontsize=9,
            )
    else:
        ax2.text(
            0.5,
            0.5,
            "Phase-space unavailable",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            color="#64748b",
            fontsize=9,
        )

    _draw_small_note(ax2, "Embedding: m=3, τ=4", x=0.03, y=0.96, fontsize=7.4)

    _style_card_axis(
        ax2,
        "Phase-space projection",
        xlabel="x[t]",
        ylabel="x[t + τ]",
    )

    # ------------------------------------------------------------
    # Panel 3: recurrence plot
    # ------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    _add_gradient_background(ax3, "#ffffff", "#f7fbff")

    if result.recurrence_matrix is not None and result.recurrence_matrix.size > 0:
        R = np.asarray(result.recurrence_matrix.astype(float), dtype=float)
        cmap_rec = LinearSegmentedColormap.from_list(
            "recurrence_modern",
            ["#ffffff", "#dbeafe", "#1d4ed8", "#0f172a"],
        )
        ax3.imshow(
            R,
            origin="lower",
            aspect="auto",
            cmap=cmap_rec,
            interpolation="nearest",
            zorder=2,
        )
        ax3.set_facecolor("#0a1728")
        ax3.tick_params(axis="both", colors="#edf4ff")
        ax3.xaxis.label.set_color("#edf4ff")
        ax3.yaxis.label.set_color("#edf4ff")
        ax3.title.set_color("#edf4ff")

        for spine in ax3.spines.values():
            spine.set_color("#365f8a")
    else:
        ax3.text(
            0.5,
            0.5,
            "Recurrence matrix unavailable",
            transform=ax3.transAxes,
            ha="center",
            va="center",
            color="#64748b",
            fontsize=9,
        )

    rr_text = _fmt_plot_value(result.recurrence_rate, ".3f")
    eps_text = _fmt_plot_value(result.epsilon, ".3f")
    _draw_small_note(ax3, f"RR = {rr_text} | ε = {eps_text}", x=0.03, y=0.96, fontsize=7.4)

    _style_card_axis(
        ax3,
        "Recurrence plot",
        xlabel="j",
        ylabel="i",
    )

    # ------------------------------------------------------------
    # Panel 4: nonlinear cycle-domain rate and half-extent
    # ------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    _add_gradient_background(ax4, "#ffffff", "#fff8f2")

    line1 = None
    line2 = None

    if result.cycle_rates_hz.size > 0:
        x_rate = np.arange(1, result.cycle_rates_hz.size + 1)
        y_rate = np.asarray(result.cycle_rates_hz, dtype=float)
        valid = np.isfinite(y_rate)

        if np.any(valid):
            line1, = ax4.plot(
                x_rate[valid],
                y_rate[valid],
                "-o",
                color=_REG_PAL["rate"],
                linewidth=2.0,
                markersize=4.2,
                markerfacecolor="white",
                markeredgewidth=1.0,
                label="Cycle rate",
                zorder=4,
            )

            mean_rate = np.nanmean(y_rate[valid])
            ax4.axhline(
                mean_rate,
                color=_REG_PAL["rate"],
                linestyle="--",
                linewidth=1.0,
                alpha=0.58,
                zorder=2,
            )

    ax4.tick_params(axis="y", colors=_REG_PAL["rate"])
    ax4.spines["left"].set_color(_REG_PAL["rate"])
    ax4.yaxis.label.set_color(_REG_PAL["rate"])

    ax4b = ax4.twinx()
    ax4b.patch.set_alpha(0.0)

    if result.cycle_extents_cents.size > 0:
        x_ext = np.arange(1, result.cycle_extents_cents.size + 1)
        y_ext = np.asarray(result.cycle_extents_cents, dtype=float)
        valid = np.isfinite(y_ext)

        if np.any(valid):
            line2, = ax4b.plot(
                x_ext[valid],
                y_ext[valid],
                "-s",
                color=_REG_PAL["extent"],
                linewidth=2.0,
                markersize=4.0,
                markerfacecolor="white",
                markeredgewidth=1.0,
                label="Cycle half-extent",
                zorder=4,
            )

            mean_extent = np.nanmean(y_ext[valid])
            ax4b.axhline(
                mean_extent,
                color=_REG_PAL["extent"],
                linestyle="--",
                linewidth=1.0,
                alpha=0.58,
                zorder=2,
            )

    ax4b.set_ylabel("Cycle half-extent (cents)", color=_REG_PAL["extent"], fontsize=8.6)
    ax4b.tick_params(axis="y", colors=_REG_PAL["extent"], labelsize=7.8)
    ax4b.spines["right"].set_color(_REG_PAL["extent"])

    handles = []
    labels = []

    if line1 is not None:
        handles.append(line1)
        labels.append("Cycle rate")
    if line2 is not None:
        handles.append(line2)
        labels.append("Cycle half-extent")

    if handles:
        leg4 = ax4.legend(handles, labels, fontsize=7.4, loc="best")
        _style_legend(leg4)

    _style_card_axis(
        ax4,
        "Nonlinear cycle-domain rate and half-extent",
        xlabel="Cycle #",
        ylabel="Cycle rate (Hz)",
    )

    # ------------------------------------------------------------
    # Panel 5: nonlinear metric profile
    # ------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])
    _add_gradient_background(ax5, "#ffffff", "#f7fff9")

    metric_names = [
        "DET",
        "L",
        "SampEn",
        "Cycle\nshimmer",
        "Cycle CV\nrate",
        "Cycle CV\nhalf-ext.",
        "Cycle\njitter",
    ]

    metric_vals_raw = [
        result.determinism,
        result.line_length,
        result.sample_entropy,
        result.shimmer_local_percent,
        result.cv_rate_percent,
        result.cv_extent_percent,
        result.jitter_local_percent,
    ]

    metric_vals_display = [
        _normalise_for_bar(result.determinism, 1.0, inverse=False),
        _normalise_for_bar(result.line_length, 15.0, inverse=False),
        _normalise_for_bar(result.sample_entropy, 2.0, inverse=True),
        _normalise_for_bar(result.shimmer_local_percent, 50.0, inverse=True),
        _normalise_for_bar(result.cv_rate_percent, 25.0, inverse=True),
        _normalise_for_bar(result.cv_extent_percent, 50.0, inverse=True),
        _normalise_for_bar(result.jitter_local_percent, 20.0, inverse=True),
    ]

    metric_vals_display = [
        0.0 if not np.isfinite(v) else float(v)
        for v in metric_vals_display
    ]

    metric_colors = [
        _REG_PAL["det"],
        _REG_PAL["line"],
        _REG_PAL["sampen"],
        _REG_PAL["shimmer"],
        _REG_PAL["cv"],
        _REG_PAL["extent"],
        _REG_PAL["jitter"],
    ]

    bars = ax5.bar(
        metric_names,
        metric_vals_display,
        color=metric_colors,
        alpha=0.86,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax5.set_ylim(0, 112)
    ax5.axhline(
        50,
        color="#94a3b8",
        linestyle="--",
        linewidth=0.9,
        alpha=0.55,
        zorder=1,
    )

    for bar, raw_val, disp_val, color in zip(
        bars,
        metric_vals_raw,
        metric_vals_display,
        metric_colors,
    ):
        raw_label = _fmt_plot_value(raw_val, ".3f")
        ax5.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(float(disp_val) + 3.0, 108.0),
            raw_label,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=color,
            fontweight="bold",
            zorder=5,
        )

    _draw_small_note(
        ax5,
        "Bars are normalized for display only.\nRaw values are printed above each bar.",
        x=0.03,
        y=0.96,
        fontsize=7.2,
    )

    _style_card_axis(
        ax5,
        "Nonlinear regularity metric profile",
        xlabel="",
        ylabel="Normalized display score (0-100)",
    )

    # ------------------------------------------------------------
    # Panel 6: summary / interpretation
    # ------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    _add_gradient_background(ax6, "#ffffff", "#f7fbff")

    gauge_ax = ax6.inset_axes([0.06, 0.790, 0.88, 0.165])
    _draw_score_gauge(gauge_ax, result.regularity_index, label="Nonlinear Regularity Index")

    mean_f0_text = _fmt_plot_value(result.mean_f0_hz, ".2f")
    mean_rate_text = _fmt_plot_value(result.mean_rate_hz, ".2f")
    mean_extent_text = _fmt_plot_value(result.mean_extent_cents, ".2f")
    sampen_text = _fmt_plot_value(result.sample_entropy, ".3f")
    det_text = _fmt_plot_value(result.determinism, ".3f")
    L_text = _fmt_plot_value(result.line_length, ".3f")
    rr_text = _fmt_plot_value(result.recurrence_rate, ".3f")
    jitter_text = _fmt_plot_value(result.jitter_local_percent, ".2f")
    shimmer_text = _fmt_plot_value(result.shimmer_local_percent, ".2f")
    cv_rate_text = _fmt_plot_value(result.cv_rate_percent, ".2f")
    cv_extent_text = _fmt_plot_value(result.cv_extent_percent, ".2f")
    reg_index_text = _fmt_plot_value(result.regularity_index, ".1f")

    table_rows = [
        ["Mean F0", f"{mean_f0_text} Hz"],
        ["Cycles", str(result.num_cycles)],
        ["Mean cycle rate", f"{mean_rate_text} Hz"],
        ["Mean cycle half-ext.", f"{mean_extent_text} cents"],
        ["SampEn", sampen_text],
        ["DET / L / RR", f"{det_text} / {L_text} / {rr_text}"],
        ["Cycle jitter / shimmer", f"{jitter_text}% / {shimmer_text}%"],
        ["Cycle CV rate", f"{cv_rate_text}%"],
        ["Cycle CV half-ext.", f"{cv_extent_text}%"],
        ["Index", f"{reg_index_text}/100"],
        ["Label", str(result.regularity_label).replace("_", " ")],
        ["Reliability", str(result.reliability_label).replace("_", " ")],
    ]

    tbl_ax = ax6.inset_axes([0.05, 0.345, 0.90, 0.390])
    tbl_ax.axis("off")

    tbl = tbl_ax.table(
        cellText=table_rows,
        colLabels=["Metric", "Value"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.0)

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

    notes_ax = ax6.inset_axes([0.05, 0.085, 0.90, 0.205])
    notes_ax.axis("off")

    notes = []

    if result.notes:
        notes.extend(result.notes[:2])

    notes.append(
        "This page describes nonlinear/cycle-domain regularity only."
    )
    notes.append(
        "Full-ROI transient behavior may influence this nonlinear view."
    )

    notes_text = "Notes\n" + _wrap_bullets(notes, width=68, max_bullets=3, max_lines=7)

    notes_ax.text(
        0.00,
        1.00,
        notes_text,
        transform=notes_ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.1,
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
        "Dynamic onset, offset, AM/FM and integrated regularity are handled in separate report pages.",
        transform=ax6.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="#64748b",
    )

    if save_path is None:
        save_path = "regularity_analysis.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path