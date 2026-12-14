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
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch

from scipy.interpolate import interp1d, PchipInterpolator, CubicSpline
from scipy.signal import butter, filtfilt

from utils import make_uniform_time_grid
import core
import filters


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
# 2.2.0 definitions of the nonlinear layer
# ---------------------------------------------------------------------
# SampEn and the recurrence analysis are computed on a period-normalised
# series: the low-passed contour is resampled at a fixed number of points
# per mean vibrato period and its one-period running mean is subtracted.
# The values therefore do not depend on the sampling rate of the contour,
# on the vibrato rate or on slow pitch drift.
NONLINEAR_POINTS_PER_PERIOD = 16
EPSILON_FLOOR = 0.30                # smallest recurrence threshold (SD units of the series)
LINE_BRIDGE_POINTS = 1               # a line may pass over this many non-recurrent points
EMBEDDING_DELAY_PERIODS = 0.25      # embedding delay = one quarter period
RQA_LINE_CAP_PERIODS = 3.0          # diagonal lines are counted up to this length
INDEX_LINE_SATURATION_PERIODS = 1.0 # L at which the L term of the index is 1
MIN_CYCLES_FOR_NONLINEAR = 3        # cycles needed to define the vibrato period
MIN_CYCLES_FOR_INDEX = 5            # below this no index and no label are reported
MAX_BRIDGED_GAP_S = 0.03            # longer holes in the F0 track split the contour
MAX_NONLINEAR_POINTS = 3000         # memory bound of the recurrence matrix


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

    # 2.2.0 additions (definitions of the nonlinear layer)
    vibrato_period_s: float = np.nan
    points_per_period: int = 0
    embedding_delay_points: int = 0
    theiler_window_points: int = 0
    line_cap_periods: float = np.nan
    num_segments: int = 1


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

def dominant_vibrato_rate(contours: List[np.ndarray], fs: float = 100.0,
                          min_rate_hz: float = 2.0, max_rate_hz: float = 15.0) -> float:
    """Frequency (Hz) of the largest spectral peak between the rate limits.

    The power spectra (Hann window, mean removed) of the given contours are
    summed. Used only to centre the detection band-pass; returns NaN when
    no contour has at least two periods of the lowest rate.
    """
    nfft = 8192
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    power = np.zeros(freqs.size, dtype=float)
    used = False
    for x in contours:
        x = _as_float_array(x)
        x = x[np.isfinite(x)]
        if x.size < 2.0 * fs / max(min_rate_hz, 1e-6):
            continue
        x = x[-nfft:]
        idx = np.arange(x.size)
        x = x - np.polyval(np.polyfit(idx, x, 1), idx)
        power += np.abs(np.fft.rfft(x * np.hanning(x.size), nfft)) ** 2
        used = True
    band = (freqs >= min_rate_hz) & (freqs <= max_rate_hz)
    if not used or not np.any(band) or not np.any(power[band] > 0):
        return np.nan
    k = int(np.flatnonzero(band)[np.argmax(power[band])])
    if 0 < k < freqs.size - 1:
        y0, y1, y2 = np.log(power[k - 1:k + 2] + 1e-300)
        den = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return float(freqs[k] + np.clip(shift, -0.5, 0.5) * (freqs[1] - freqs[0]))
    return float(freqs[k])


def _empty_cycle_data() -> Dict[str, np.ndarray]:
    empty_f = np.array([], dtype=float)
    empty_i = np.array([], dtype=int)
    return {
        "peak_indices": empty_i, "trough_indices": empty_i,
        "cycle_peak_indices": empty_i, "cycle_trough_indices": empty_i,
        "cycle_times_s": empty_f, "cycle_rates_hz": empty_f, "cycle_extents_cents": empty_f,
        "cycle_adjacent_to_previous": np.array([], dtype=bool),
        "cycle_start_times_s": empty_f, "cycle_end_times_s": empty_f,
    }


def detect_local_vibrato_cycles(
    times_uniform: np.ndarray,
    cents_contour: np.ndarray,
    fs: float = 100.0,
    min_rate_hz: float = 2.0,
    max_rate_hz: float = 15.0,
    peak_prominence_cents: float = 12.0,
    min_extent_cents: float = 12.0,
    rate_hint_hz: Optional[float] = None,
    edge_guard_periods: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Detect vibrato cycles (peak to peak) in a uniformly sampled cents contour.

    2.2.0: the extrema are identified exactly as in the primary cycle model
    (core.detect_vibrato_cycles with cycle_model.py):

    1. A band-pass around the vibrato rate (0.55 to 1.65 times
       ``rate_hint_hz``, or the dominant rate of the contour) gives a
       detection contour with one peak and one trough per vibrato period,
       whatever the shape of the cycle. Until 2.1.1 the peaks of the 20 Hz
       low-passed contour were used directly; a cycle with two nearly equal
       local maxima (strong second harmonic) was then split or paired with
       the wrong maximum, which gave 26 % jitter for a periodic contour.
    2. Each extremum is timed on the 20 Hz low-passed contour and its level
       is read on the given contour (cycle_model.locate_extrema).
    3. Half-cycles are filtered by half-extent (``min_extent_cents`` / 2)
       and rate, and those next to a boundary of the vibrato are removed
       (core.exclude_edge_half_cycles, ``edge_guard_periods``).
    4. A cycle is a falling half-cycle followed by the rising one: period
       between two peaks, half-extent = mean of the two half-cycle
       half-extents.

    ``cents_contour`` should be the unfiltered contour.

    Returns a dictionary containing:
    - peak_indices, trough_indices (all detected extrema, sample indices)
    - cycle_peak_indices, cycle_trough_indices (first peak and trough of each cycle)
    - cycle_times_s, cycle_rates_hz, cycle_extents_cents (half-extent)
    - cycle_adjacent_to_previous (the cycle starts at the peak where the
      previous one ended)
    - cycle_start_times_s, cycle_end_times_s (times of the two peaks)
    """
    times_uniform = _as_float_array(times_uniform)
    cents_contour = _as_float_array(cents_contour)
    out = _empty_cycle_data()

    valid = np.isfinite(times_uniform) & np.isfinite(cents_contour)
    if np.sum(valid) < 5:
        return out
    where = np.flatnonzero(valid)
    t = times_uniform[valid]
    x = cents_contour[valid] - float(np.median(cents_contour[valid]))

    rate0 = rate_hint_hz
    if rate0 is None or not np.isfinite(rate0):
        rate0 = dominant_vibrato_rate([x], fs=fs, min_rate_hz=min_rate_hz, max_rate_hz=max_rate_hz)
    if not np.isfinite(rate0):
        return out
    low = max(0.25, 0.55 * rate0)
    high = min(1.65 * rate0, 0.45 * fs)
    if not high > low:
        return out
    detection = filters.apply_bandpass_filter(x, fs=fs, lowcut=low, highcut=high, order=4, preserve_nans=True)

    distance = max(1, int(0.75 * fs / max(max_rate_hz, 1e-6)))
    _, _, _, extents, t_valid, raw_valid, all_idx = core.detect_vibrato_cycles(
        t, x, detection, prominence=peak_prominence_cents, distance=distance, smoothing_window=3,
        extent_mode="hoe", extent_source="raw", extremum_model="shape_adaptive",
    )
    idx = np.asarray(all_idx, dtype=int)
    kinds = getattr(all_idx, "extrema_kinds", None)
    if idx.size < 2 or kinds is None:
        return out
    kinds = np.asarray(kinds, dtype=object)
    out["peak_indices"] = where[idx[kinds == "peak"]]
    out["trough_indices"] = where[idx[kinds == "trough"]]

    params = core.compute_cycle_parameters(t_valid, raw_valid, extents, all_idx, extent_mode="hoe")
    params = core.filter_vibrato_cycles(params, min_half_extent=0.5 * float(min_extent_cents),
                                        max_half_extent=np.inf, min_rate_hz=min_rate_hz, max_rate_hz=max_rate_hz)
    if edge_guard_periods and params:
        params, _ = core.exclude_edge_half_cycles(params, t, x, guard_periods=float(edge_guard_periods),
                                                  max_gap_s=2.5 / float(fs))

    acc: Dict[str, list] = {k: [] for k in out if k.startswith("cycle_")}
    last_end = np.nan
    for a, b in zip(params[:-1], params[1:]):
        if not (a.get("extrema_kind_1") == "peak" and b.get("extrema_kind_2") == "peak"):
            continue
        if abs(a["extrema_time_2_s"] - b["extrema_time_1_s"]) > 1e-9:
            continue
        period = b["extrema_time_2_s"] - a["extrema_time_1_s"]
        if not (np.isfinite(period) and period > 0):
            continue
        rate = 1.0 / period
        if rate < min_rate_hz or rate > max_rate_hz:
            continue
        acc["cycle_peak_indices"].append(int(where[a["extrema_idx_1"]]))
        acc["cycle_trough_indices"].append(int(where[a["extrema_idx_2"]]))
        acc["cycle_times_s"].append(period)
        acc["cycle_rates_hz"].append(rate)
        acc["cycle_extents_cents"].append(0.5 * (a["half_extent_cents"] + b["half_extent_cents"]))
        acc["cycle_adjacent_to_previous"].append(bool(abs(a["extrema_time_1_s"] - last_end) <= 1e-9))
        acc["cycle_start_times_s"].append(a["extrema_time_1_s"])
        acc["cycle_end_times_s"].append(b["extrema_time_2_s"])
        last_end = b["extrema_time_2_s"]
    for k, v in acc.items():
        out[k] = np.asarray(v, dtype=out[k].dtype)
    return out


def _local_perturbation_percent(values: np.ndarray, adjacent: Optional[np.ndarray]) -> float:
    """100 x mean |x[i] - x[i-1]| / mean x over neighbouring cycles only."""
    x = _as_float_array(values)
    ok = np.isfinite(x) & (x > 0)
    if np.sum(ok) < 2:
        return np.nan
    pair = ok[1:] & ok[:-1]
    if adjacent is not None:
        adj = np.asarray(adjacent, dtype=bool)
        if adj.size == x.size:
            pair &= adj[1:]
    if not np.any(pair):
        return np.nan
    mean_val = float(np.mean(x[ok]))
    if mean_val <= 0:
        return np.nan
    return float(np.mean(np.abs(np.diff(x))[pair]) / mean_val * 100.0)


def compute_vibrato_jitter_local(periods_s: np.ndarray, adjacent: Optional[np.ndarray] = None) -> float:
    """
    Local vibrato jitter: mean absolute difference between the periods of
    neighbouring cycles divided by the mean period, in percent.

    ``adjacent[i]`` (optional, from ``detect_local_vibrato_cycles``) tells
    whether cycle i directly follows cycle i - 1. Cycles separated by a
    rejected cycle, an F0 gap or a segment boundary are not differenced.
    """
    return _local_perturbation_percent(periods_s, adjacent)


def compute_vibrato_shimmer_local(extents_cents: np.ndarray, adjacent: Optional[np.ndarray] = None) -> float:
    """
    Local vibrato shimmer: mean absolute difference between the half-extents
    of neighbouring cycles divided by the mean half-extent, in percent.
    """
    return _local_perturbation_percent(extents_cents, adjacent)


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

    The value depends on how many samples the series has per vibrato cycle.
    ``analyze_vibrato_regularity`` therefore calls it on a series resampled
    to a fixed number of points per vibrato period (2.2.0).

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

    templates = np.array([x[i:i + m + 1] for i in range(len(x) - m)], dtype=float)
    return _sample_entropy_from_templates(templates, m, r, distance)


def _sample_entropy_from_templates(templates: np.ndarray, m: int, r: float, distance: str = "chebyshev") -> float:
    """SampEn = -ln(A / B) from rows of m + 1 consecutive values.

    Richman & Moorman (2000): the same templates are used for lengths m
    (first m values of each row) and m + 1; self-matches are excluded.
    """
    templates = np.asarray(templates, dtype=float)
    if templates.ndim != 2 or templates.shape[0] < 2:
        return np.nan

    if distance == "euclidean":
        def dist(a, b):
            return np.sqrt(np.sum((a - b) ** 2, axis=1))
    elif distance == "manhattan":
        def dist(a, b):
            return np.sum(np.abs(a - b), axis=1)
    else:
        def dist(a, b):
            return np.max(np.abs(a - b), axis=1)

    count_m = 0
    count_m1 = 0
    short = templates[:, :m]
    for i in range(templates.shape[0] - 1):
        count_m += int(np.sum(dist(short[i + 1:], short[i]) <= r))
        count_m1 += int(np.sum(dist(templates[i + 1:], templates[i]) <= r))

    if count_m <= 0 or count_m1 <= 0:
        return np.inf
    return float(-np.log(count_m1 / count_m)) + 0.0


def sample_entropy_segments(segments: List[np.ndarray], m: int = 3, r: float = 0.1,
                            distance: str = "chebyshev", delay: int = 1) -> float:
    """SampEn pooled over several contiguous series (already normalised).

    Templates are formed inside each series, so no template spans a gap;
    matches are counted over all templates. With ``delay`` > 1 the template
    values are ``delay`` samples apart (x[i], x[i + delay], ...). With a
    delay of a quarter vibrato period, m = 3 values span half a period and
    fix the phase of the cycle, so a strictly periodic contour of any shape
    has SampEn 0. With consecutive samples (delay 1) a cycle that contains
    two similar stretches, such as a crest with two maxima, matches itself
    over m samples and not over m + 1, and a periodic contour is given a
    positive entropy.
    """
    rows = []
    delay = max(1, int(delay))
    offsets = delay * np.arange(m + 1)
    for seg in segments:
        x = _as_float_array(seg)
        x = x[np.isfinite(x)]
        rows.extend(x[i + offsets] for i in range(len(x) - m * delay))
    if len(rows) < 2:
        return np.nan
    return _sample_entropy_from_templates(np.asarray(rows, dtype=float), m, r, distance)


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

    metric = str(metric).strip().lower()
    D = np.zeros((X.shape[0], X.shape[0]), dtype=float)
    for k in range(X.shape[1]):
        diff = np.abs(X[:, k][:, None] - X[:, k][None, :])
        if metric == "chebyshev":
            np.maximum(D, diff, out=D)
        elif metric == "manhattan":
            D += diff
        else:
            D += diff ** 2
    if metric not in ("chebyshev", "manhattan"):
        np.sqrt(D, out=D)
    return D


def _outside_theiler_band(n: int, theiler_window: int,
                          segment_starts: Optional[np.ndarray] = None) -> np.ndarray:
    """Boolean n x n mask of the pairs (i, j) that may recur.

    |i - j| > theiler_window (never the diagonal) and, when the vectors come
    from several separately embedded segments, both in the same segment:
    the time between two segments is unknown, so a pair across segments has
    no lag and cannot form a diagonal line.
    """
    idx = np.arange(n, dtype=np.int32)
    mask = np.abs(idx[:, None] - idx[None, :]) > max(0, int(theiler_window))
    if segment_starts is not None:
        st = np.asarray(segment_starts, dtype=int)
        st = st[(st > 0) & (st < n)]
        if st.size:
            seg = np.searchsorted(st, idx, side="right")
            mask &= seg[:, None] == seg[None, :]
    return mask


def recurrence_rate_from_matrix(R: np.ndarray, exclude_diagonal: bool = True, theiler_window: int = 0,
                                segment_starts: Optional[np.ndarray] = None) -> float:
    """
    Recurrence rate of a boolean recurrence matrix: recurrent pairs divided
    by the pairs that may recur (|i - j| > theiler_window when the diagonal
    is excluded).
    """
    if R.size == 0:
        return np.nan

    R = np.asarray(R, dtype=bool)
    n = R.shape[0]
    if n < 2:
        return np.nan

    if exclude_diagonal:
        mask = _outside_theiler_band(n, theiler_window, segment_starts)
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
    theiler_window: int = 0,
    segment_starts: Optional[np.ndarray] = None,
    epsilon_floor: float = EPSILON_FLOOR,
) -> Tuple[np.ndarray, float, float]:
    """
    Recurrence matrix whose recurrence rate equals the target.

    2.2.0: epsilon is the ``target_rr`` quantile of the distances between
    all pairs outside the Theiler window (|i - j| > theiler_window), so the
    achieved recurrence rate equals the target. Epsilon is never smaller
    than ``epsilon_floor`` (0.30 SD of the series): below it the threshold
    would follow deviations far smaller than the vibrato (see the comment
    in the code), and the recurrence rate is then larger than the target.
    epsilon was searched on a grid of step ``epsilon_step``; the achieved
    rate then ranged from 0.03 to 0.06 and DET fell to 0.85 for a perfect
    sinusoid whose period was commensurate with the grid. ``epsilon_step``
    is kept in the signature for compatibility and is not used.

    Pairs inside the Theiler window are neighbours in time (the trajectory
    passing through its own vicinity), not recurrences; they are excluded
    from the matrix, from the recurrence rate and from DET / L. So are
    pairs of vectors from different segments (``segment_starts``: index of
    the first vector of each separately embedded segment). The main
    diagonal is set True (line of identity) for display only.

    Returns
    -------
    R : np.ndarray
        Boolean recurrence matrix.
    epsilon : float
        Selected threshold.
    rr : float
        Achieved recurrence rate (pairs outside the Theiler window).
    """
    if embedded.size == 0 or embedded.shape[0] < 2:
        return np.empty((0, 0), dtype=bool), np.nan, np.nan

    D = pairwise_distances(embedded, metric=metric)
    n = D.shape[0]
    allowed = _outside_theiler_band(n, theiler_window, segment_starts)
    values = D[allowed]
    if values.size == 0:
        return np.empty((0, 0), dtype=bool), np.nan, np.nan

    max_dist = float(np.nanmax(values))
    if not np.isfinite(max_dist) or max_dist <= 0:
        return np.zeros_like(D, dtype=bool), 0.0, 0.0

    target = float(np.clip(target_rr, 0.0, 1.0))
    epsilon = float(np.quantile(values, target))
    # The quantile adapts to the signal: for a nearly periodic contour it
    # shrinks until it resolves whatever small deviation is left (tracker
    # noise of a fraction of a cent, interpolation error), and the measures
    # then describe that residue instead of the vibrato. The threshold is
    # therefore not taken below ``epsilon_floor`` (in units of the SD of the
    # series). Below the floor the recurrence rate exceeds the target and
    # DET and L fall gradually as the deviations grow towards the floor.
    epsilon = max(epsilon, float(epsilon_floor))
    R = (D <= epsilon) & allowed
    rr = float(np.sum(R) / values.size)
    np.fill_diagonal(R, True)
    return R, epsilon, rr


def _diagonal_lines(R: np.ndarray, lmin: int = 2, theiler_window: int = 0,
                    segment_starts: Optional[np.ndarray] = None,
                    bridge: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonal lines of the upper triangle outside the Theiler window.

    Returns (lengths, censored, points). A line is censored when its true
    length is unknown because it reaches the border of the matrix or a
    boundary between two separately embedded segments. Lines never continue
    across such a boundary. With ``bridge`` = 1 a line passes over a single
    non-recurrent point between two recurrent ones (the point counts in the
    length); ``points`` is the number of recurrent points of each line.
    """
    R = np.asarray(R, dtype=bool)
    n = R.shape[0]
    is_start = np.zeros(n + 1, dtype=bool)
    if segment_starts is not None:
        st = np.asarray(segment_starts, dtype=int)
        is_start[st[(st > 0) & (st < n)]] = True
    lengths: List[int] = []
    censored: List[bool] = []
    points: List[int] = []
    for k in range(max(1, int(theiler_window) + 1), n):
        rec = np.diag(R, k=k)
        m = rec.size
        if m == 0 or not rec.any():
            continue
        # brk[i]: element i cannot continue the line of element i - 1
        brk = is_start[:m] | is_start[k:k + m]
        brk[0] = True
        nxt_break = np.concatenate([brk[1:], [True]])
        d = rec
        if bridge and m >= 3:
            hole = np.zeros(m, dtype=bool)
            hole[1:-1] = ~rec[1:-1] & rec[:-2] & rec[2:] & ~brk[1:-1] & ~brk[2:]
            d = rec | hole
        prev = np.concatenate([[False], d[:-1]])
        nxt = np.concatenate([d[1:], [False]])
        starts = np.flatnonzero(d & (~prev | brk))
        ends = np.flatnonzero(d & (~nxt | nxt_break))
        ln = ends - starts + 1
        cens = brk[starts] | nxt_break[ends]
        csum = np.concatenate([[0], np.cumsum(rec)])
        pts = csum[ends + 1] - csum[starts]
        keep = ln >= lmin
        lengths.extend(ln[keep].tolist())
        censored.extend(cens[keep].tolist())
        points.extend(pts[keep].tolist())
    return (np.asarray(lengths, dtype=int), np.asarray(censored, dtype=bool),
            np.asarray(points, dtype=int))


def _extract_diagonal_line_lengths_upper_triangle(R: np.ndarray, lmin: int = 2) -> np.ndarray:
    """
    Extract diagonal line lengths from the upper triangle of a recurrence matrix,
    excluding the line of identity.

    This avoids double-counting mirrored diagonals.
    """
    return _diagonal_lines(R, lmin=lmin)[0]


def compute_rqa_metrics(
    R: np.ndarray,
    lmin: int = 2,
    theiler_window: int = 0,
    segment_starts: Optional[np.ndarray] = None,
    line_cap: Optional[int] = None,
    bridge: int = 0,
) -> Dict[str, float]:
    """
    Compute basic recurrence quantification metrics.

    Metrics returned
    ----------------
    recurrence_rate
    determinism
    line_length
    line_length_uncapped, n_lines, n_lines_at_cap

    Definitions
    -----------
    - DET: proportion of recurrent points (outside the Theiler window)
      belonging to diagonal lines of length >= lmin.
    - L (``line_length``): mean diagonal line length in samples of the
      embedded series.

      Without ``line_cap`` this is the plain mean of all lines
      (``line_length_uncapped``). For a nearly periodic signal the lines
      span the whole matrix, so that mean grows with the duration of the
      signal and is not a property of the signal.

      With ``line_cap`` (2.2.0) L is the restricted mean line length
      E[min(length, cap)]: a line of at least ``line_cap`` samples counts as
      ``line_cap``; a shorter line counts with its length unless it is cut
      by the border of the matrix or by a segment boundary, in which case
      its length is unknown and it is left out. L is NaN when the matrix
      is too small to contain a line of ``line_cap`` samples.
    """
    R = np.asarray(R, dtype=bool)
    nan_out = {"recurrence_rate": np.nan, "determinism": np.nan, "line_length": np.nan,
               "line_length_uncapped": np.nan, "n_lines": 0, "n_lines_at_cap": 0}
    if R.size == 0 or R.shape[0] < 2:
        return nan_out

    n = R.shape[0]
    w = max(0, int(theiler_window))
    rr = recurrence_rate_from_matrix(R, exclude_diagonal=True, theiler_window=w,
                                     segment_starts=segment_starts)
    if segment_starts is not None:
        R = R & _outside_theiler_band(n, w, segment_starts)
    bounds = np.concatenate([[0], np.asarray(segment_starts, dtype=int) if segment_starts is not None else [], [n]])
    longest_block = int(np.max(np.diff(np.unique(np.clip(bounds, 0, n)))))
    recurrent_points_upper = int(np.sum(np.triu(R, k=w + 1)))
    if recurrent_points_upper == 0:
        out = dict(nan_out)
        out.update({"recurrence_rate": rr, "determinism": 0.0, "line_length": 0.0, "line_length_uncapped": 0.0})
        return out

    lengths, censored, points = _diagonal_lines(R, lmin=lmin, theiler_window=w,
                                                segment_starts=segment_starts, bridge=bridge)
    if lengths.size == 0:
        out = dict(nan_out)
        out.update({"recurrence_rate": rr, "determinism": 0.0, "line_length": 0.0, "line_length_uncapped": 0.0})
        return out

    det = float(np.sum(points)) / recurrent_points_upper
    uncapped = float(np.mean(lengths))
    n_cap = 0
    if line_cap is None:
        L = uncapped
    else:
        cap = int(line_cap)
        at_cap = lengths >= cap
        usable = at_cap | ~censored
        n_cap = int(np.sum(at_cap))
        if cap < 1 or (longest_block - w - 1) < cap:
            L = np.nan
        elif not np.any(usable):
            L = np.nan
        else:
            L = float(np.mean(np.minimum(lengths[usable], cap)))

    return {
        "recurrence_rate": rr,
        "determinism": float(det),
        "line_length": L,
        "line_length_uncapped": uncapped,
        "n_lines": int(lengths.size),
        "n_lines_at_cap": n_cap,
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
    line_length_saturation: float = INDEX_LINE_SATURATION_PERIODS,
) -> float:
    """
    Compute a preliminary 0-100 regularity index.

    This is NOT a literal reproduction of the published PCA model.
    It is a transparent heuristic that follows the same qualitative direction:
    - higher DET and higher L push regularity upward
    - higher SampEn pushes regularity downward
    - higher cycle-to-cycle variability pushes regularity downward

    Terms (each clipped to 0..1) and weights:
    0.35 DET + 0.20 L / line_length_saturation + 0.20 (1 - SampEn / 2)
    + 0.10 (1 - CV rate / 25 %) + 0.05 (1 - CV half-extent / 50 %)
    + 0.05 (1 - jitter / 20 %) + 0.05 (1 - shimmer / 50 %).
    The weights and scales are heuristic and have not been validated
    against perceptual or physiological criteria.

    2.2.0: L is the restricted mean line length in vibrato periods and its
    term saturates at ``line_length_saturation`` = 1 period (until 2.1.1:
    12 samples of the 100 Hz contour, 0.66 period at 5.5 Hz). A strictly
    periodic vibrato reaches 100. The index is NaN when any input is
    missing; until 2.1.1 a missing input was scored as 0, which gave, for
    example, 75 to a pitch glide without vibrato. An infinite SampEn (no
    template match at all) is a valid result and scores 0 for that term.
    """
    inputs = [det, line_length, cv_rate, cv_extent, jitter_local, shimmer_local]
    if not all(np.isfinite(v) for v in inputs) or np.isnan(sampen):
        return np.nan
    if not (np.isfinite(line_length_saturation) and line_length_saturation > 0):
        return np.nan

    det_term = np.clip(det, 0.0, 1.0)
    L_term = np.clip(line_length / line_length_saturation, 0.0, 1.0)
    sampen_term = 1.0 - np.clip(sampen / 2.0, 0.0, 1.0)
    cv_rate_term = 1.0 - np.clip(cv_rate / 25.0, 0.0, 1.0)
    cv_extent_term = 1.0 - np.clip(cv_extent / 50.0, 0.0, 1.0)
    jitter_term = 1.0 - np.clip(jitter_local / 20.0, 0.0, 1.0)
    shimmer_term = 1.0 - np.clip(shimmer_local / 50.0, 0.0, 1.0)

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


# Label thresholds (2.2.0). Each class needs every listed condition.
# Columns: DET >=, L (vibrato periods) >=, SampEn <=, jitter % <=, CV rate % <=,
# shimmer % <=, CV half-extent % <=.
LABEL_THRESHOLDS = {
    "Highly regular / quasi-periodic": (0.98, 0.40, 0.25, 3.0, 4.0, 6.0, 10.0),
    "Moderately regular": (0.90, 0.25, 0.60, 7.0, 8.0, 12.0, 20.0),
}
# "Irregular / complex" when DET is below, L is below, or any other measure is above:
LABEL_IRREGULAR = (0.80, 0.18, 0.90, 12.0, 14.0, 25.0, 40.0)


def classify_regularity(
    det: float,
    line_length: float,
    sampen: float,
    num_cycles: int,
    cv_rate: Optional[float] = None,
    cv_extent: Optional[float] = None,
    jitter_local: Optional[float] = None,
    shimmer_local: Optional[float] = None,
) -> str:
    """
    Preliminary qualitative regularity label.

    2.2.0: the label uses the recurrence measures (DET, L in vibrato
    periods, SampEn) and, when they are supplied, the cycle-to-cycle
    measures (jitter, CV of rate, shimmer, CV of half-extent). A class is
    given only when every available measure meets its threshold
    (``LABEL_THRESHOLDS``); "Irregular / complex" when any measure passes
    its ``LABEL_IRREGULAR`` limit. Until 2.1.1 the cycle measures were
    ignored, so a vibrato with 10 % rate jitter could be "Highly regular".
    The thresholds were set on synthetic contours of known irregularity
    (tests/audit_2_2_cycle_regularity.py); they are descriptive and have
    not been validated on voices.
    """
    if num_cycles < MIN_CYCLES_FOR_INDEX:
        return "Insufficient data"

    if not (np.isfinite(det) and np.isfinite(line_length) and (np.isfinite(sampen) or sampen == np.inf)):
        return "Undetermined"

    cycle = [jitter_local, cv_rate, shimmer_local, cv_extent]
    cycle = [np.nan if v is None else float(v) for v in cycle]

    def meets(th):
        if not (det >= th[0] and line_length >= th[1] and sampen <= th[2]):
            return False
        return all((not np.isfinite(v)) or v <= lim for v, lim in zip(cycle, th[3:]))

    for label, th in LABEL_THRESHOLDS.items():
        if meets(th):
            return label
    th = LABEL_IRREGULAR
    if (det < th[0] or line_length < th[1] or sampen > th[2]
            or any(np.isfinite(v) and v > lim for v, lim in zip(cycle, th[3:]))):
        return "Irregular / complex"
    return "Mixed or transition-rich"


# ---------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------

def split_contour_segments(times: np.ndarray, values: np.ndarray,
                           max_gap_s: Optional[float] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split a contour at holes in its time axis (unvoiced stretches, region boundaries).

    Frames with a missing time or value are dropped first. A new segment
    starts where two consecutive remaining frames are further apart than
    ``max_gap_s`` (default: 30 ms or 2.5 frame steps, whichever is larger).
    Shorter holes are bridged by the resampling interpolation.
    """
    t = _as_float_array(times)
    v = _as_float_array(values)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    if t.size < 2:
        return []
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    d = np.diff(t)
    pos = d[d > 0]
    step = float(np.median(pos)) if pos.size else np.nan
    if max_gap_s is None:
        max_gap_s = max(MAX_BRIDGED_GAP_S, 2.5 * step) if np.isfinite(step) else MAX_BRIDGED_GAP_S
    cuts = np.flatnonzero(d > float(max_gap_s) + 1e-9) + 1
    return [(tt, vv) for tt, vv in zip(np.split(t, cuts), np.split(v, cuts)) if tt.size >= 2]


def period_normalised_series(times_uniform: np.ndarray, contour: np.ndarray, period_s: float,
                             points_per_period: int = NONLINEAR_POINTS_PER_PERIOD,
                             origin_s: Optional[float] = None) -> np.ndarray:
    """Contour resampled at ``points_per_period`` points per vibrato period, detrended.

    The contour (cubic-spline interpolated) is sampled every
    period / points_per_period seconds and its running mean over exactly one
    period (trapezoidal window) is subtracted. That window has zero gain at
    the vibrato rate and its harmonics and unit gain at zero frequency, so
    it removes pitch drift and slow pitch movement without changing the
    vibrato cycle. Half a period is lost at each end. Returns an empty
    array when fewer than two periods remain. ``origin_s`` puts the sampling
    instants on the grid origin_s + k x step, so that several segments of
    one note are sampled at the same phases.
    """
    t = _as_float_array(times_uniform)
    x = _as_float_array(contour)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    n_pp = 2 * max(2, int(round(points_per_period / 2.0)))
    if t.size < 4 or not (np.isfinite(period_s) and period_s > 0):
        return np.array([], dtype=float)
    step = float(period_s) / n_pp
    first = t[0]
    if origin_s is not None and np.isfinite(origin_s):
        first = origin_s + step * np.ceil((t[0] - origin_s) / step - 1e-9)
    n = int(np.floor((t[-1] - first) / step + 1e-9)) + 1
    if n < 3 * n_pp + 1:
        return np.array([], dtype=float)
    grid = first + step * np.arange(n)
    y = CubicSpline(t, x)(grid)
    kernel = np.ones(n_pp + 1, dtype=float)
    kernel[0] = kernel[-1] = 0.5
    kernel /= n_pp
    baseline = np.convolve(y, kernel, mode="valid")
    half = n_pp // 2
    return y[half:half + baseline.size] - baseline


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
    max_gap_s: Optional[float] = None,
    points_per_period: Optional[int] = NONLINEAR_POINTS_PER_PERIOD,
    embedding_delay_periods: Optional[float] = EMBEDDING_DELAY_PERIODS,
    line_cap_periods: float = RQA_LINE_CAP_PERIODS,
    epsilon_floor: float = EPSILON_FLOOR,
) -> RegularityResult:
    """
    End-to-end regularity analysis from a pitch contour.

    Pipeline (2.2.0)
    ----------------
    1. Convert pitch to cents relative to mean f0.
    2. Split the contour at holes in the time axis (unvoiced stretches and
       boundaries between analysed regions). Pass the original time stamps
       of the frames: a time axis that was closed up over a hole hides it.
    3. Per segment: resample to a uniform grid and extract full cycles
       (peak to peak) with their rate and half-extent, with the extremum
       identification of the primary cycle model
       (:func:`detect_local_vibrato_cycles`).
    4. Local jitter and shimmer between neighbouring cycles only; CVs over
       all cycles.
    5. Per run of neighbouring cycles (so only where vibrato is present):
       resample the low-passed contour at ``points_per_period`` points per
       vibrato period and subtract its one-period running mean (see
       :func:`period_normalised_series`); z-score over all runs.
    6. Sample Entropy on that series (templates inside runs, template
       values a quarter period apart).
    7. Phase-space embedding with a delay of ``embedding_delay_periods``
       vibrato periods; recurrence matrix with epsilon at the
       ``target_recurrence_rate`` quantile and a Theiler window of
       (dimension - 1) x delay; recurrences are counted inside segments.
    8. DET and L. L is the restricted mean diagonal line length (cap
       ``line_cap_periods``), expressed in vibrato periods; a line may pass
       over one non-recurrent point.
    9. Index and label, only when at least 5 cycles were found.

    ``embedding_delay`` (samples) and ``epsilon_step`` are kept for
    compatibility. ``embedding_delay`` is used only when
    ``embedding_delay_periods`` or ``points_per_period`` is None (legacy
    series on the uniform grid, delay in samples); ``epsilon_step`` is not
    used.
    """
    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)

    if times.size != pitch_hz.size:
        raise ValueError("times and pitch_hz must have the same length")

    cents_raw, mean_f0_hz = hz_to_cents_relative_to_mean_f0(pitch_hz)

    uniform: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for seg_t, seg_c in split_contour_segments(times, cents_raw, max_gap_s=max_gap_s):
        t_u, c_u = resample_to_uniform_time(seg_t, seg_c, new_sr=resample_fs, method=resample_method)
        if t_u is None or c_u is None or len(t_u) < 5:
            continue
        reg = lowpass_filter_contour(c_u, fs=resample_fs, cutoff_hz=lowpass_cutoff_hz,
                                     order=lowpass_order, preserve_nans=True)
        uniform.append((t_u, c_u, reg))
    rate_hint = dominant_vibrato_rate([reg for _, _, reg in uniform], fs=resample_fs,
                                      min_rate_hz=min_rate_hz, max_rate_hz=max_rate_hz)

    t_parts: List[np.ndarray] = []
    raw_parts: List[np.ndarray] = []
    reg_parts: List[np.ndarray] = []
    seg_contours: List[Tuple[np.ndarray, np.ndarray]] = []
    vibrato_runs: List[Tuple[int, List[float]]] = []   # (segment, peak times of one run of cycles)
    keys = ("peak_indices", "trough_indices", "cycle_peak_indices", "cycle_trough_indices",
            "cycle_times_s", "cycle_rates_hz", "cycle_extents_cents", "cycle_adjacent_to_previous")
    collected: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    offset = 0
    for t_u, c_u, reg in uniform:
        cd = detect_local_vibrato_cycles(
            t_u, c_u, fs=resample_fs, min_rate_hz=min_rate_hz, max_rate_hz=max_rate_hz,
            peak_prominence_cents=peak_prominence_cents, min_extent_cents=min_extent_cents,
            rate_hint_hz=rate_hint,
        )
        if t_parts:
            # One empty sample between segments keeps them apart in plots.
            t_parts.append(np.array([t_parts[-1][-1] + 1.0 / resample_fs]))
            raw_parts.append(np.array([np.nan]))
            reg_parts.append(np.array([np.nan]))
            offset += 1
        for k in keys[:4]:
            collected[k].append(np.asarray(cd[k], dtype=int) + offset)
        for k in keys[4:7]:
            collected[k].append(np.asarray(cd[k], dtype=float))
        adj = np.asarray(cd["cycle_adjacent_to_previous"], dtype=bool).copy()
        if adj.size:
            adj[0] = False
        collected[keys[7]].append(adj)
        for start, end, joined in zip(cd["cycle_start_times_s"], cd["cycle_end_times_s"], adj):
            if joined and vibrato_runs:
                vibrato_runs[-1][1].append(float(end))
            else:
                vibrato_runs.append((len(seg_contours), [float(start), float(end)]))
        t_parts.append(t_u)
        raw_parts.append(c_u)
        reg_parts.append(reg)
        seg_contours.append((t_u, reg))
        offset += len(t_u)

    if not t_parts:
        raise ValueError("Failed to create a valid uniformly sampled regularity contour.")

    t_uniform = np.concatenate(t_parts)
    cents_uniform = np.concatenate(raw_parts)
    cents_regularized = np.concatenate(reg_parts)
    cycle_data = {k: np.concatenate(v) for k, v in collected.items()}
    num_segments = len(seg_contours)

    cycle_times_s = cycle_data["cycle_times_s"]
    cycle_rates_hz = cycle_data["cycle_rates_hz"]
    cycle_extents_cents = cycle_data["cycle_extents_cents"]
    adjacent = cycle_data["cycle_adjacent_to_previous"]
    num_cycles = int(len(cycle_times_s))

    jitter_local = compute_vibrato_jitter_local(cycle_times_s, adjacent)
    shimmer_local = compute_vibrato_shimmer_local(cycle_extents_cents, adjacent)

    cv_rate = compute_cv_from_series(cycle_rates_hz)
    cv_extent = compute_cv_from_series(cycle_extents_cents)

    notes: List[str] = []

    # ---------------- nonlinear layer ----------------
    sampen = det = line_length = rr = epsilon = np.nan
    line_cap_used = np.nan
    # Vibrato period: common slope of peak time against cycle number over
    # all runs of neighbouring cycles (least squares). A mean of the cycle
    # periods is dominated by the timing error of the first and last peak;
    # an error of 0.1 % already shifts the period-normalised series by 0.3
    # points over 20 cycles.
    period_s = np.nan
    if num_cycles >= MIN_CYCLES_FOR_NONLINEAR:
        sxy = sxx = 0.0
        for _, peaks in vibrato_runs:
            k = np.arange(len(peaks), dtype=float)
            sxy += float(np.sum((k - k.mean()) * (np.asarray(peaks) - np.mean(peaks))))
            sxx += float(np.sum((k - k.mean()) ** 2))
        period_s = sxy / sxx if sxx > 0 else np.nan
    period_mode = points_per_period is not None and embedding_delay_periods is not None
    n_pp = 0
    delay = max(1, int(embedding_delay))
    series: List[np.ndarray] = []
    if period_mode and np.isfinite(period_s) and period_s > 0:
        n_pp = 2 * max(2, int(round(points_per_period / 2.0)))
        delay = max(1, int(round(float(embedding_delay_periods) * n_pp)))
        # Only where vibrato cycles were found: each run of neighbouring
        # cycles, from its first to its last peak (half a period more on
        # each side is needed for the one-period running mean). A straight
        # stretch before the vibrato or an interruption is not part of the
        # series.
        origin = float(vibrato_runs[0][1][0]) if vibrato_runs else np.nan
        for seg, peaks in vibrato_runs:
            t_u, reg = seg_contours[seg]
            inside = (t_u >= peaks[0] - 0.5 * period_s - 2.0 / resample_fs) & \
                     (t_u <= peaks[-1] + 0.5 * period_s + 2.0 / resample_fs)
            series.append(period_normalised_series(t_u[inside], reg[inside], period_s, n_pp, origin_s=origin))
    elif not period_mode:
        series = [reg[np.isfinite(reg)] for _, reg in seg_contours]
    span = (embedding_dimension - 1) * delay
    series = [x for x in series if x.size > max(span, sampen_m + 1)]
    span = (embedding_dimension - 1) * delay
    series = [x for x in series if x.size > max(span, sampen_m + 1)]

    total = int(sum(x.size for x in series))
    if total > MAX_NONLINEAR_POINTS:
        # Keep the centre of the pooled series (memory bound of the recurrence matrix).
        drop = total - MAX_NONLINEAR_POINTS
        head, tail = drop // 2, drop - drop // 2
        trimmed: List[np.ndarray] = []
        for x in series:
            cut = min(head, x.size)
            x, head = x[cut:], head - cut
            trimmed.append(x)
        for i in range(len(trimmed) - 1, -1, -1):
            cut = min(tail, trimmed[i].size)
            trimmed[i] = trimmed[i][:trimmed[i].size - cut]
            tail -= cut
        series = [x for x in trimmed if x.size > max(span, sampen_m + 1)]
        notes.append("Long note: the nonlinear measures use the central part of the contour.")

    contour_z_valid = np.array([], dtype=float)
    embedded = np.empty((0, embedding_dimension), dtype=float)
    R = np.empty((0, 0), dtype=bool)
    if series:
        pooled = np.concatenate(series)
        sd = float(np.std(pooled, ddof=0))
        if sd > 0:
            mu = float(np.mean(pooled))
            z_series = [(x - mu) / sd for x in series]
            contour_z_valid = np.concatenate(z_series)
            sampen = sample_entropy_segments(z_series, m=sampen_m, r=sampen_r, distance=sampen_distance,
                                             delay=delay if n_pp else 1)
            blocks = [phase_space_embedding(z, dimension=embedding_dimension, delay=delay) for z in z_series]
            blocks = [blk for blk in blocks if blk.shape[0] > 0]
            if blocks:
                embedded = np.vstack(blocks)
                starts = np.cumsum([0] + [blk.shape[0] for blk in blocks[:-1]])
                R, epsilon, rr = adaptive_recurrence_matrix(
                    embedded, target_rr=target_recurrence_rate, epsilon_step=epsilon_step,
                    metric="euclidean", theiler_window=span, segment_starts=starts,
                    epsilon_floor=epsilon_floor,
                )
                cap = int(round(line_cap_periods * n_pp)) if n_pp else None
                if cap is not None:
                    # A run of cycles shorter than the cap cannot hold a line
                    # of that length; the cap is then the longest line the
                    # longest run can hold (reported as line_cap_periods).
                    # The nearest recurrence of a vibrato lies one period away.
                    feasible = max(blk.shape[0] for blk in blocks) - max(span + 1, n_pp)
                    cap = min(cap, feasible) if feasible >= n_pp else cap
                    line_cap_used = cap / float(n_pp)
                rqa = compute_rqa_metrics(R, lmin=lmin, theiler_window=span,
                                          segment_starts=starts, line_cap=cap, bridge=LINE_BRIDGE_POINTS)
                det = rqa["determinism"]
                rr = rqa["recurrence_rate"]
                # In period mode L is expressed in vibrato periods.
                line_length = rqa["line_length"] / n_pp if n_pp else rqa["line_length"]

    mean_rate = _safe_mean(cycle_rates_hz)
    mean_extent = _safe_mean(cycle_extents_cents)

    if num_cycles >= MIN_CYCLES_FOR_INDEX:
        regularity_index = compute_preliminary_regularity_index(
            det=det,
            line_length=line_length,
            sampen=sampen,
            cv_rate=cv_rate,
            cv_extent=cv_extent,
            jitter_local=jitter_local,
            shimmer_local=shimmer_local,
            line_length_saturation=INDEX_LINE_SATURATION_PERIODS if n_pp else 12.0,
        )
    else:
        regularity_index = np.nan

    regularity_label = classify_regularity(
        det=det,
        line_length=line_length,
        sampen=sampen,
        num_cycles=num_cycles,
        cv_rate=cv_rate,
        cv_extent=cv_extent,
        jitter_local=jitter_local,
        shimmer_local=shimmer_local,
    )

    reliability_label = assess_reliability(
        num_cycles=num_cycles,
        n_samples=int(len(contour_z_valid)),
        sample_entropy=sampen,
        determinism=det,
    )

    if num_cycles < MIN_CYCLES_FOR_INDEX:
        notes.append("Fewer than 5 vibrato cycles were found; no regularity index or label is reported.")
    if num_segments > 1:
        notes.append(f"The contour has {num_segments} separate segments; cycles are not compared across them.")
    if np.isfinite(sampen) and sampen > 1.5:
        notes.append("High Sample Entropy suggests strong complexity or instability.")
    if np.isfinite(cv_extent) and cv_extent > 40:
        notes.append("Half-extent variability is relatively high across cycles.")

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
        num_cycles=num_cycles,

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

        vibrato_period_s=period_s,
        points_per_period=int(n_pp),
        embedding_delay_points=int(delay),
        theiler_window_points=int(span),
        line_cap_periods=float(line_cap_used),
        num_segments=int(num_segments),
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

        # 2.2.0: definitions behind SampEn / DET / L (L is in vibrato periods)
        "Regularity_L_periods": result.line_length,
        "Regularity_LineCap_periods": result.line_cap_periods,
        "Regularity_VibratoPeriod_s": result.vibrato_period_s,
        "Regularity_PointsPerPeriod": result.points_per_period,
        "Regularity_EmbeddingDelay_points": result.embedding_delay_points,
        "Regularity_TheilerWindow_points": result.theiler_window_points,
        "Regularity_NumSegments": result.num_segments,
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
        hspace=0.34,
        wspace=0.30,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.875, bottom=0.065)

    # Title and file name on separate lines above the panel titles.
    fig.suptitle(
        "VibratoScope - Nonlinear Regularity Analysis",
        fontsize=16,
        fontweight="bold",
        color="#edf4ff",
        y=0.985,
    )
    fig.text(0.5, 0.938, base_name, ha="center", va="center", fontsize=11.5, color="#b7c9e6")

    # ------------------------------------------------------------
    # Panel 1: mean-centered and regularized contour
    # ------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _add_gradient_background(ax1, "#ffffff", "#f5fbff")

    valid_raw = np.isfinite(result.times_uniform) & np.isfinite(result.cents_raw_mean_centered)
    valid_reg = np.isfinite(result.times_uniform) & np.isfinite(result.cents_regularized)

    if np.any(valid_raw):
        ax1.plot(
            result.times_uniform,
            result.cents_raw_mean_centered,
            label="Mean-centered contour",
            linewidth=1.20,
            color=_REG_PAL["pitch"],
            alpha=0.52,
            zorder=2,
        )

    if np.any(valid_reg):
        ax1.plot(
            result.times_uniform,
            result.cents_regularized,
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
    # Room below the contour for the legend, so that it covers no data.
    y_lo, y_hi = ax1.get_ylim()
    ax1.set_ylim(y_lo - 0.20 * (y_hi - y_lo), y_hi)
    leg1 = ax1.legend(fontsize=7.4, loc="lower center", ncol=4, columnspacing=1.2, handlelength=1.6)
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

            ax2.margins(0.22)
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

    emb_dim = result.embedded.shape[1] if (result.embedded is not None and result.embedded.ndim == 2) else 0
    if result.points_per_period:
        emb_note = (f"Embedding: m={emb_dim}, τ={result.embedding_delay_points} points "
                    f"({result.embedding_delay_points / result.points_per_period:.2f} period)")
    else:
        emb_note = f"Embedding: m={emb_dim}, τ={result.embedding_delay_points} samples"
    _draw_small_note(ax2, emb_note, x=0.03, y=0.96, fontsize=7.4)

    _style_card_axis(
        ax2,
        "Phase-space projection",
        xlabel="x[t]  (z-scored, detrended contour)",
        ylabel="x[t + τ]",
    )

    # ------------------------------------------------------------
    # Panel 3: recurrence plot
    # ------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    _add_gradient_background(ax3, "#ffffff", "#f7fbff")

    if result.recurrence_matrix is not None and result.recurrence_matrix.size > 0:
        R = np.asarray(result.recurrence_matrix, dtype=float)
        # Dark panel background with light recurrence points, as in the
        # other panels of the report.
        cmap_rec = ListedColormap(["#0a1728", "#7dd3fc"])
        n_pp = float(result.points_per_period) if result.points_per_period else 1.0
        span = R.shape[0] / n_pp
        ax3.imshow(
            R,
            origin="lower",
            aspect="auto",
            cmap=cmap_rec,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            extent=(0.0, span, 0.0, span),
            zorder=2,
        )
        ax3.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax3.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    else:
        ax3.text(
            0.5,
            0.5,
            "Recurrence matrix unavailable",
            transform=ax3.transAxes,
            ha="center",
            va="center",
            color="#b7c9e6",
            fontsize=9,
        )

    rr_text = _fmt_plot_value(result.recurrence_rate, ".3f")
    eps_text = _fmt_plot_value(result.epsilon, ".3f")
    unit = "vibrato periods" if result.points_per_period else "samples"

    _style_card_axis(
        ax3,
        f"Recurrence plot (RR = {rr_text}, ε = {eps_text})",
        xlabel=f"Time j ({unit})",
        ylabel=f"Time i ({unit})",
    )
    ax3.grid(False)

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

    # Minimum axis spans: a regular vibrato must look regular. Without them
    # the axes zoom into hundredths of a cent or of a hertz.
    def _span(axis, values, min_half_span, rel_half_span, below=1.0):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return
        centre = 0.5 * (float(np.min(v)) + float(np.max(v)))
        half = 0.5 * (float(np.max(v)) - float(np.min(v)))
        half = max(1.15 * half, min_half_span, rel_half_span * abs(float(np.mean(v))))
        # 30 % head-room above the data for the legend.
        axis.set_ylim(centre - below * half, centre + 1.6 * half)

    # Different lower margins keep two flat series from lying on each other.
    _span(ax4, result.cycle_rates_hz, 0.25, 0.05, below=1.0)        # at least +/- 0.25 Hz or 5 %
    _span(ax4b, result.cycle_extents_cents, 2.0, 0.10, below=1.9)   # at least +/- 2 cents or 10 %
    ax4.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True, min_n_ticks=1))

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
        leg4 = ax4b.legend(handles, labels, fontsize=7.4, loc="upper center", ncol=2)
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
        "L\n(periods)" if result.points_per_period else "L",
        "SampEn",
        "Cycle\nshimmer\n(half-ext.)",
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
        _normalise_for_bar(result.line_length,
                           INDEX_LINE_SATURATION_PERIODS if result.points_per_period else 15.0,
                           inverse=False),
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

    ax5.set_ylim(0, 130)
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
        ["DET / L (periods) / RR" if result.points_per_period else "DET / L / RR",
         f"{det_text} / {L_text} / {rr_text}"],
        ["Cycle jitter / half-ext. shimmer", f"{jitter_text}% / {shimmer_text}%"],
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