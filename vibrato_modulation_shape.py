from __future__ import annotations

"""
vibrato_modulation_shape.py
===========================

Optional Modulation Shape module for Vibrato Scope 2.0.

Purpose
-------
This module complements the existing cycle-based, dynamic, nonlinear, and
integrated regularity analyses. It does NOT replace them.

The central distinction is:

    regularity != sinusoidal purity

A vibrato can be periodic and stable while not being a pure sine wave. This
module therefore describes the *shape* and spectral concentration of the
frequency-modulation function, rather than treating sinusoidality as the whole
meaning of regularity.

Recommended input
-----------------
Use the de-drifted vibrato component in cents, preferably produced by
vibrato_dynamics.py:

    dyn_result.times_uniform
    dyn_result.vibrato_component_cents
    dyn_result.vibrato_phase_rad              # optional
    dyn_result.dynamic_rate_hz                # optional
    dyn_result.dynamic_extent_cents           # optional

Main outputs
------------
1. Modulation spectrum descriptors
   - dominant modulation frequency
   - second strongest modulation frequency
   - dominant power fraction
   - dominant-vs-second purity ratio
   - normalized modulation spectral entropy
   - spectral centroid and bandwidth

2. Shape descriptors
   - cycle-to-cycle waveform similarity
   - positive/negative excursion balance
   - crest/trough asymmetry
   - optional rolling spectral-shape track

3. Labels
   - sinusoidal_like
   - regular_non_sinusoidal
   - complex_or_irregular
   - insufficient_data

Interpretation note
-------------------
The DAFmod-like value implemented here is NOT claimed to be a literal
reproduction of Herbst et al.'s DAFmod. It is a transparent, DAFmod-inspired
modulation-purity descriptor based on the relative dominance of the strongest
spectral component in the vibrato-band modulation spectrum.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from scipy.signal import hilbert, find_peaks, get_window
from scipy.interpolate import interp1d


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------

MODULATION_SHAPE_DEFAULTS: Dict[str, float | str | bool | int] = {
    # Vibrato modulation band. These should usually match vibrato_dynamics.py.
    "min_mod_freq_hz": 2.0,
    "max_mod_freq_hz": 15.0,

    # Spectrum computation
    "zero_pad_factor": 8,
    "window_type": "hann",
    "exclude_near_dominant_hz": 0.60,
    "dominant_band_halfwidth_hz": 0.50,
    "entropy_bin_width_hz": 0.50,
    "top_n_components": 5,
    "interpolate_dominant_peak": True,
    "asymmetry_complete_cycles_only": True,
    "asymmetry_upsample_factor": 10,

    # Rolling spectrum
    "compute_rolling_shape": True,
    "rolling_window_s": 0.80,
    "rolling_step_s": 0.10,
    "rolling_min_valid_fraction": 0.60,

    # Cycle-shape analysis
    "cycle_points": 100,
    "min_cycles_for_shape": 3,
    "min_samples_per_cycle": 5,

    # Interpretation thresholds. These are deliberately conservative and
    # should be treated as transparent heuristics, not validated cutoffs.
    "high_waveform_similarity": 0.78,
    "moderate_waveform_similarity": 0.55,
    "high_spectral_entropy": 0.62,
    "low_spectral_entropy": 0.35,
    "high_dominant_fraction": 0.55,
    "high_dominant_band_fraction": 0.80,
    "high_purity_ratio": 0.78,
    "high_sine_template_correlation": 0.995,
    "max_sine_template_nrmse": 0.030,
    "min_shape_half_range_cents": 8.0,
}


MODULATION_SHAPE_OPTION_HELP: Dict[str, str] = {
    "min_mod_freq_hz": (
        "Minimum modulation frequency used for the modulation-shape spectrum. "
        "Values below this are treated as drift or very slow contour movement."
    ),
    "max_mod_freq_hz": (
        "Maximum modulation frequency used for the modulation-shape spectrum. "
        "Values above this are treated as fast irregularity or tracking noise."
    ),
    "exclude_near_dominant_hz": (
        "Frequency region around the dominant modulation peak that is ignored "
        "when looking for the second strongest independent component."
    ),
    "compute_rolling_shape": (
        "If enabled, the module also computes rolling-window modulation-shape "
        "descriptors across the note. This shows whether modulation shape changes "
        "over time."
    ),
    "rolling_window_s": (
        "Duration of the rolling window used for local modulation-shape analysis."
    ),
    "rolling_step_s": (
        "Step size between rolling windows. Smaller values produce denser local tracks."
    ),
}


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------

@dataclass
class ModulationShapeResult:
    """Container for note-level and rolling modulation-shape descriptors."""

    duration_s: float
    reliability_label: str
    shape_label: str

    # Spectrum arrays
    spectrum_freq_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    spectrum_power: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    spectrum_power_norm: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    # Global modulation spectrum metrics
    dominant_mod_freq_hz: float = np.nan
    dominant_power: float = np.nan
    dominant_power_fraction: float = np.nan
    dominant_band_power_fraction: float = np.nan
    second_mod_freq_hz: float = np.nan
    second_power: float = np.nan
    second_band_power_fraction: float = np.nan
    second_to_dominant_power_ratio: float = np.nan
    dominant_vs_second_purity_ratio: float = np.nan
    modulation_spectral_entropy: float = np.nan
    modulation_spectral_concentration: float = np.nan
    modulation_spectral_centroid_hz: float = np.nan
    modulation_spectral_bandwidth_hz: float = np.nan

    # Top spectral components
    top_component_freqs_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    top_component_power_fractions: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    # Cycle waveform-shape metrics
    n_shape_cycles: int = 0
    waveform_similarity_mean: float = np.nan
    waveform_similarity_sd: float = np.nan
    waveform_similarity_index: float = np.nan
    sine_template_correlation: float = np.nan
    sine_template_r2: float = np.nan
    sine_template_nrmse: float = np.nan
    waveform_template: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    cycle_waveforms: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))

    # Asymmetry / non-sinusoidal shape descriptors
    positive_excursion_mean_cents: float = np.nan
    negative_excursion_mean_cents: float = np.nan
    pos_neg_balance_ratio: float = np.nan
    pos_neg_asymmetry_percent: float = np.nan
    crest_trough_asymmetry_percent: float = np.nan
    slope_rise_fall_asymmetry_percent: float = np.nan
    modulation_half_range_cents: float = np.nan

    # Rolling descriptors
    rolling_centers_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_dominant_freq_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_dominant_power_fraction: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_dominant_band_power_fraction: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_purity_ratio: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_spectral_entropy: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    notes: List[str] = field(default_factory=list)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _as_float_array(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _finite_or_nan(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return np.nan
    return out if np.isfinite(out) else np.nan


def _safe_mean(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmean(x))


def _safe_std(x: np.ndarray, ddof: int = 1) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size <= ddof:
        return np.nan
    return float(np.nanstd(x, ddof=ddof))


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


def _safe_sampling_rate(times: np.ndarray) -> float:
    times = _as_float_array(times)
    valid = np.isfinite(times)
    if np.sum(valid) < 3:
        return np.nan
    diffs = np.diff(times[valid])
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return np.nan
    return float(1.0 / np.nanmedian(diffs))


def _clip01(value: float) -> float:
    if not np.isfinite(value):
        return np.nan
    return float(np.clip(value, 0.0, 1.0))


def _zscore_cycle(x: np.ndarray) -> np.ndarray:
    x = _as_float_array(x)
    if x.size == 0:
        return x
    mu = np.nanmean(x)
    sd = np.nanstd(x, ddof=0)
    if not np.isfinite(sd) or sd <= 1e-12:
        return x - mu
    return (x - mu) / sd


def _corr_safe(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_float_array(x)
    y = _as_float_array(y)
    n = min(x.size, y.size)
    if n < 3:
        return np.nan
    x = x[:n]
    y = y[:n]
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return np.nan
    xv = x[valid]
    yv = y[valid]
    sx = np.nanstd(xv, ddof=0)
    sy = np.nanstd(yv, ddof=0)
    if sx <= 1e-12 or sy <= 1e-12:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


# -----------------------------------------------------------------------------
# Spectrum analysis
# -----------------------------------------------------------------------------

def compute_modulation_spectrum(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute the vibrato-band modulation spectrum of the de-drifted F0 contour.

    This operates on the vibrato modulation component in cents, not on the raw
    audio waveform.
    """
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    times = _as_float_array(times)
    x = _as_float_array(vibrato_component_cents)
    n = min(times.size, x.size)
    times = times[:n]
    x = x[:n]

    valid = np.isfinite(times) & np.isfinite(x)
    if np.sum(valid) < 8:
        return _empty_spectrum_result()

    t = times[valid]
    y = x[valid]
    fs = _safe_sampling_rate(t)
    if not np.isfinite(fs) or fs <= 0:
        return _empty_spectrum_result()

    # Ensure uniform-ish grid. The dynamics module should already provide this,
    # but this makes the function safer for external use.
    t0 = float(t[0])
    t1 = float(t[-1])
    if t1 <= t0:
        return _empty_spectrum_result()

    # 2.1.0: exact 1/fs spacing.  The former floor((t1 - t0) * fs) + 1
    # with linspace lost one sample whenever the product fell just below an
    # integer in floating point (e.g. 2.99 * 100 = 298.999...), stretching
    # the grid and biasing the dominant modulation frequency by +0.3%.
    n_uniform = int(np.floor((t1 - t0) * fs + 1e-6)) + 1
    if n_uniform < 8:
        return _empty_spectrum_result()

    t_uniform = t0 + np.arange(n_uniform, dtype=float) / fs
    interp = interp1d(t, y, kind="linear", bounds_error=False, fill_value=np.nan)
    y_uniform = np.asarray(interp(t_uniform), dtype=float)
    y_uniform = _nan_interp_1d(y_uniform)
    y_uniform = y_uniform - np.nanmean(y_uniform)

    if not np.any(np.isfinite(y_uniform)) or np.nanstd(y_uniform) <= 1e-12:
        return _empty_spectrum_result()

    window_type = str(opts.get("window_type", "hann"))
    try:
        win = get_window(window_type, y_uniform.size, fftbins=True)
    except Exception:
        win = np.hanning(y_uniform.size)

    yw = y_uniform * win

    zero_pad_factor = max(1, int(opts.get("zero_pad_factor", 8)))
    n_fft = int(2 ** np.ceil(np.log2(max(yw.size * zero_pad_factor, 8))))

    spec = np.fft.rfft(yw, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(spec) ** 2

    low = float(opts["min_mod_freq_hz"])
    high = float(opts["max_mod_freq_hz"])
    band = np.isfinite(freqs) & (freqs >= low) & (freqs <= high) & np.isfinite(power)

    if np.sum(band) < 3:
        return _empty_spectrum_result()

    f_band = freqs[band]
    p_band = power[band].astype(float)
    p_band[p_band < 0] = 0.0
    total = float(np.sum(p_band))

    if not np.isfinite(total) or total <= 0:
        return _empty_spectrum_result()

    p_norm = p_band / total

    # Dominant component.
    dom_idx = int(np.argmax(p_band))
    dom_freq = float(f_band[dom_idx])
    # 2.1.0: quadratic interpolation of the log-power peak (QIFFT; Smith &
    # Serra 1987) removes the FFT-grid quantization of the dominant
    # modulation frequency (up to half a bin, 0.012 Hz at 3 s).
    if bool(opts.get("interpolate_dominant_peak", True)) and 0 < dom_idx < p_band.size - 1:
        a, b, c = np.log(np.maximum(p_band[dom_idx - 1:dom_idx + 2], 1e-300))
        denom = a - 2.0 * b + c
        if np.isfinite(denom) and denom < 0:
            offset = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
            dom_freq = float(dom_freq + offset * (f_band[1] - f_band[0]))
    dom_power = float(p_band[dom_idx])
    dom_fraction = float(p_norm[dom_idx])

    # Band-integrated dominant fraction. This is more meaningful than a
    # single FFT-bin fraction when the spectrum is windowed and zero-padded.
    band_halfwidth_hz = float(opts.get("dominant_band_halfwidth_hz", 0.50))
    if not np.isfinite(band_halfwidth_hz) or band_halfwidth_hz <= 0:
        band_halfwidth_hz = 0.50
    dom_band_mask = np.abs(f_band - dom_freq) <= band_halfwidth_hz
    dominant_band_fraction = float(np.sum(p_norm[dom_band_mask])) if np.any(dom_band_mask) else dom_fraction

    # Second independent component, excluding a small region around dominant.
    exclude_hz = float(opts.get("exclude_near_dominant_hz", 0.60))
    second_mask = np.abs(f_band - dom_freq) >= exclude_hz
    if np.any(second_mask):
        p_second_region = p_band.copy()
        p_second_region[~second_mask] = -np.inf
        sec_idx = int(np.argmax(p_second_region))
        sec_freq = float(f_band[sec_idx]) if np.isfinite(p_second_region[sec_idx]) else np.nan
        sec_power = float(p_band[sec_idx]) if np.isfinite(p_second_region[sec_idx]) else np.nan
    else:
        sec_freq = np.nan
        sec_power = np.nan

    if np.isfinite(sec_power):
        sec_band_mask = (np.abs(f_band - sec_freq) <= band_halfwidth_hz) & (~dom_band_mask)
        second_band_fraction = float(np.sum(p_norm[sec_band_mask])) if np.any(sec_band_mask) else float(sec_power / total)
    else:
        second_band_fraction = np.nan

    if np.isfinite(second_band_fraction) and dominant_band_fraction > 0:
        second_to_dom = float(second_band_fraction / dominant_band_fraction)
        # DAFmod-inspired, but transparent: 1.0 means the dominant band greatly
        # exceeds the second independent band; 0.5 means equal bands.
        purity_ratio = float(dominant_band_fraction / (dominant_band_fraction + second_band_fraction))
    elif np.isfinite(sec_power) and dom_power > 0:
        second_to_dom = float(sec_power / dom_power)
        purity_ratio = float(dom_power / (dom_power + sec_power))
    else:
        second_to_dom = np.nan
        purity_ratio = np.nan

    # Normalized spectral entropy: 0 = concentrated; 1 = flat/complex.
    # Use coarse frequency bins so zero-padding does not artificially inflate entropy.
    entropy_bin_width = float(opts.get("entropy_bin_width_hz", 0.50))
    if not np.isfinite(entropy_bin_width) or entropy_bin_width <= 0:
        entropy_bin_width = 0.50
    bins = np.arange(low, high + entropy_bin_width, entropy_bin_width)
    if bins.size < 3 or bins[-1] < high:
        bins = np.append(bins, high)
    hist, _ = np.histogram(f_band, bins=bins, weights=p_band)
    if np.sum(hist) > 0 and hist.size > 1:
        p_entropy = hist / np.sum(hist)
        p_safe = p_entropy[p_entropy > 0]
        entropy = float(-np.sum(p_safe * np.log(p_safe)) / np.log(hist.size))
    else:
        p_safe = p_norm[p_norm > 0]
        entropy = float(-np.sum(p_safe * np.log(p_safe)) / np.log(p_norm.size)) if p_safe.size > 1 else 0.0

    concentration = float(1.0 - entropy)

    centroid = float(np.sum(f_band * p_norm))
    bandwidth = float(np.sqrt(np.sum(((f_band - centroid) ** 2) * p_norm)))

    # Top components using local peaks if possible; fallback to raw sorted bins.
    top_n = max(1, int(opts.get("top_n_components", 5)))
    peaks, _ = find_peaks(p_band)
    if peaks.size > 0:
        order = peaks[np.argsort(p_band[peaks])[::-1]]
    else:
        order = np.argsort(p_band)[::-1]

    # Keep components separated enough to avoid reporting the same broad peak.
    selected: List[int] = []
    for idx in order:
        if len(selected) >= top_n:
            break
        if all(abs(f_band[idx] - f_band[j]) >= exclude_hz for j in selected):
            selected.append(int(idx))

    top_freqs = np.asarray([f_band[i] for i in selected], dtype=float)
    top_fracs = np.asarray([p_norm[i] for i in selected], dtype=float)

    return {
        "spectrum_freq_hz": f_band,
        "spectrum_power": p_band,
        "spectrum_power_norm": p_norm,
        "dominant_mod_freq_hz": dom_freq,
        "dominant_power": dom_power,
        "dominant_power_fraction": dom_fraction,
        "dominant_band_power_fraction": dominant_band_fraction,
        "second_mod_freq_hz": sec_freq,
        "second_power": sec_power,
        "second_band_power_fraction": second_band_fraction,
        "second_to_dominant_power_ratio": second_to_dom,
        "dominant_vs_second_purity_ratio": purity_ratio,
        "modulation_spectral_entropy": entropy,
        "modulation_spectral_concentration": concentration,
        "modulation_spectral_centroid_hz": centroid,
        "modulation_spectral_bandwidth_hz": bandwidth,
        "top_component_freqs_hz": top_freqs,
        "top_component_power_fractions": top_fracs,
    }


def _empty_spectrum_result() -> Dict[str, Any]:
    return {
        "spectrum_freq_hz": np.array([], dtype=float),
        "spectrum_power": np.array([], dtype=float),
        "spectrum_power_norm": np.array([], dtype=float),
        "dominant_mod_freq_hz": np.nan,
        "dominant_power": np.nan,
        "dominant_power_fraction": np.nan,
        "dominant_band_power_fraction": np.nan,
        "second_mod_freq_hz": np.nan,
        "second_power": np.nan,
        "second_band_power_fraction": np.nan,
        "second_to_dominant_power_ratio": np.nan,
        "dominant_vs_second_purity_ratio": np.nan,
        "modulation_spectral_entropy": np.nan,
        "modulation_spectral_concentration": np.nan,
        "modulation_spectral_centroid_hz": np.nan,
        "modulation_spectral_bandwidth_hz": np.nan,
        "top_component_freqs_hz": np.array([], dtype=float),
        "top_component_power_fractions": np.array([], dtype=float),
    }


# -----------------------------------------------------------------------------
# Cycle waveform shape
# -----------------------------------------------------------------------------

def compute_cycle_waveform_similarity(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    phase_rad: Optional[np.ndarray] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Estimate whether the modulation waveform repeats consistently across cycles.

    This is important because a repeated non-sinusoidal waveform can be regular
    even if its spectrum is not concentrated in one pure sinusoidal component.
    """
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    times = _as_float_array(times)
    x = _as_float_array(vibrato_component_cents)
    n = min(times.size, x.size)
    times = times[:n]
    x = x[:n]

    valid = np.isfinite(times) & np.isfinite(x)
    if np.sum(valid) < 10:
        return _empty_cycle_shape_result(opts)

    t = times.copy()
    y = x.copy()
    y[~np.isfinite(y)] = np.nan
    y_fill = _nan_interp_1d(y)

    if phase_rad is not None:
        ph = _as_float_array(phase_rad)
        if ph.size != n:
            ph = None
    else:
        ph = None

    if ph is None or not np.any(np.isfinite(ph)):
        try:
            ph = np.unwrap(np.angle(hilbert(y_fill)))
        except Exception:
            return _empty_cycle_shape_result(opts)
    else:
        ph = ph[:n]
        ph = _nan_interp_1d(ph)
        ph = np.unwrap(ph)

    # Build cycle boundaries from 2π phase crossings.
    finite_phase = np.isfinite(ph) & np.isfinite(t) & np.isfinite(y_fill)
    if np.sum(finite_phase) < 10:
        return _empty_cycle_shape_result(opts)

    t = t[finite_phase]
    y_fill = y_fill[finite_phase]
    ph = ph[finite_phase]

    # Normalize phase start to first complete cycle after the first sample.
    phase0 = ph[0]
    k_start = int(np.ceil(phase0 / (2.0 * np.pi)))
    k_end = int(np.floor(ph[-1] / (2.0 * np.pi)))

    if k_end <= k_start:
        return _empty_cycle_shape_result(opts)

    targets = np.arange(k_start, k_end + 1, dtype=float) * 2.0 * np.pi

    # Phase should be monotonic after unwrap for a clean component. If local
    # glitches exist, sorting by phase allows interpolation, but duplicated phase
    # values must be removed.
    order = np.argsort(ph)
    ph_sorted = ph[order]
    t_sorted = t[order]
    y_sorted = y_fill[order]

    keep = np.ones_like(ph_sorted, dtype=bool)
    keep[1:] = np.diff(ph_sorted) > 1e-9
    ph_sorted = ph_sorted[keep]
    t_sorted = t_sorted[keep]
    y_sorted = y_sorted[keep]

    if ph_sorted.size < 4:
        return _empty_cycle_shape_result(opts)

    try:
        boundary_times = np.interp(targets, ph_sorted, t_sorted)
        # Interpolate the waveform directly in phase space.  Time-domain
        # linear interpolation with only 6-8 samples per fast cycle can make a
        # perfect sine appear non-sinusoidal.
        phase_interp_kind = "cubic" if ph_sorted.size >= 4 else "linear"
        phase_to_signal = interp1d(
            ph_sorted,
            y_sorted,
            kind=phase_interp_kind,
            bounds_error=False,
            fill_value=np.nan,
            assume_sorted=True,
        )
    except Exception:
        return _empty_cycle_shape_result(opts)

    cycle_points = max(25, int(opts.get("cycle_points", 100)))
    min_samples_per_cycle = max(3, int(opts.get("min_samples_per_cycle", 5)))

    cycles: List[np.ndarray] = []
    periods: List[float] = []

    for i in range(len(boundary_times) - 1):
        t0 = float(boundary_times[i])
        t1 = float(boundary_times[i + 1])
        if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
            continue

        phase_start = float(targets[i])
        phase_end = float(targets[i + 1])
        source_mask = (ph_sorted >= phase_start) & (ph_sorted <= phase_end)
        if np.sum(source_mask) < min_samples_per_cycle:
            continue

        phase_grid = np.linspace(phase_start, phase_end, cycle_points, endpoint=False)
        try:
            cy = np.asarray(phase_to_signal(phase_grid), dtype=float)
        except Exception:
            continue

        if np.sum(np.isfinite(cy)) < max(10, cycle_points // 4):
            continue

        cy = _nan_interp_1d(cy)
        cycles.append(cy)
        periods.append(t1 - t0)

    min_cycles = int(opts.get("min_cycles_for_shape", 3))
    if len(cycles) < min_cycles:
        return _empty_cycle_shape_result(opts)
    complete_span = (float(boundary_times[0]), float(boundary_times[-1]))

    cycle_matrix = np.vstack(cycles)
    zcycles = np.vstack([_zscore_cycle(c) for c in cycle_matrix])
    template = np.nanmedian(zcycles, axis=0)

    corrs = np.asarray([_corr_safe(row, template) for row in zcycles], dtype=float)
    corrs = corrs[np.isfinite(corrs)]

    if corrs.size == 0:
        sim_mean = np.nan
        sim_sd = np.nan
        sim_index = np.nan
    else:
        sim_mean = float(np.nanmean(corrs))
        sim_sd = float(np.nanstd(corrs, ddof=1)) if corrs.size > 1 else 0.0
        # Map [-1, 1] to [0, 100], but in practice correlations below 0 mean
        # very poor repeated-shape consistency.
        sim_index = float(np.clip((sim_mean + 1.0) / 2.0, 0.0, 1.0) * 100.0)

    return {
        "n_shape_cycles": int(len(cycles)),
        "waveform_similarity_mean": sim_mean,
        "waveform_similarity_sd": sim_sd,
        "waveform_similarity_index": sim_index,
        "waveform_template": template,
        "cycle_waveforms": cycle_matrix,
        "cycle_periods_s": np.asarray(periods, dtype=float),
        "complete_cycle_span_s": complete_span,
    }


def _empty_cycle_shape_result(opts: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_shape_cycles": 0,
        "waveform_similarity_mean": np.nan,
        "waveform_similarity_sd": np.nan,
        "waveform_similarity_index": np.nan,
        "waveform_template": np.array([], dtype=float),
        "cycle_waveforms": np.empty((0, int(opts.get("cycle_points", 100))), dtype=float),
        "cycle_periods_s": np.array([], dtype=float),
    }


def compute_sine_template_fit(waveform_template: np.ndarray) -> Dict[str, float]:
    """
    Compare the median cycle template with the best-fitting sinusoid.

    This separates two ideas:
    - repeated waveform consistency
    - sinusoidal purity of that repeated waveform

    A stable triangular or asymmetric cycle can have high waveform consistency
    but lower sine-template similarity.
    """
    y = _as_float_array(waveform_template)
    y = y[np.isfinite(y)]
    if y.size < 12:
        return {
            "sine_template_correlation": np.nan,
            "sine_template_r2": np.nan,
            "sine_template_nrmse": np.nan,
        }

    y = y - np.nanmean(y)
    phase = np.linspace(0.0, 2.0 * np.pi, y.size, endpoint=False)
    X = np.column_stack([
        np.sin(phase),
        np.cos(phase),
        np.ones_like(phase),
    ])

    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
    except Exception:
        return {
            "sine_template_correlation": np.nan,
            "sine_template_r2": np.nan,
            "sine_template_nrmse": np.nan,
        }

    corr = _corr_safe(y, y_hat)

    ss_res = float(np.nansum((y - y_hat) ** 2))
    ss_tot = float(np.nansum((y - np.nanmean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

    amp = 0.5 * (float(np.nanpercentile(y, 95)) - float(np.nanpercentile(y, 5)))
    rmse = float(np.sqrt(np.nanmean((y - y_hat) ** 2)))
    nrmse = float(rmse / max(abs(amp), 1e-12)) if np.isfinite(rmse) else np.nan

    return {
        "sine_template_correlation": corr,
        "sine_template_r2": r2,
        "sine_template_nrmse": nrmse,
    }


# -----------------------------------------------------------------------------
# Asymmetry descriptors
# -----------------------------------------------------------------------------

def compute_modulation_asymmetry(vibrato_component_cents: np.ndarray) -> Dict[str, float]:
    """Compute simple shape asymmetry descriptors around the local zero line."""
    x = _as_float_array(vibrato_component_cents)
    x = x[np.isfinite(x)]
    if x.size < 5:
        return {
            "positive_excursion_mean_cents": np.nan,
            "negative_excursion_mean_cents": np.nan,
            "pos_neg_balance_ratio": np.nan,
            "pos_neg_asymmetry_percent": np.nan,
            "crest_trough_asymmetry_percent": np.nan,
            "slope_rise_fall_asymmetry_percent": np.nan,
            "modulation_half_range_cents": np.nan,
        }

    half_range = 0.5 * (float(np.nanpercentile(x, 95)) - float(np.nanpercentile(x, 5)))

    pos = x[x > 0]
    neg = np.abs(x[x < 0])

    pos_mean = float(np.nanmean(pos)) if pos.size > 0 else np.nan
    neg_mean = float(np.nanmean(neg)) if neg.size > 0 else np.nan

    if np.isfinite(pos_mean) and np.isfinite(neg_mean) and (pos_mean + neg_mean) > 0:
        balance_ratio = float(pos_mean / (neg_mean + 1e-12))
        asym_pct = float(abs(pos_mean - neg_mean) / ((pos_mean + neg_mean) / 2.0) * 100.0)
    else:
        balance_ratio = np.nan
        asym_pct = np.nan

    p95 = np.nanpercentile(x, 95)
    p05 = np.nanpercentile(x, 5)
    if np.isfinite(p95) and np.isfinite(p05) and (abs(p95) + abs(p05)) > 0:
        crest_trough_asym = float(abs(abs(p95) - abs(p05)) / ((abs(p95) + abs(p05)) / 2.0) * 100.0)
    else:
        crest_trough_asym = np.nan

    dx = np.diff(x)
    rise = dx[dx > 0]
    fall = np.abs(dx[dx < 0])
    rise_mean = float(np.nanmean(rise)) if rise.size > 0 else np.nan
    fall_mean = float(np.nanmean(fall)) if fall.size > 0 else np.nan
    if np.isfinite(rise_mean) and np.isfinite(fall_mean) and (rise_mean + fall_mean) > 0:
        slope_asym = float(abs(rise_mean - fall_mean) / ((rise_mean + fall_mean) / 2.0) * 100.0)
    else:
        slope_asym = np.nan

    return {
        "positive_excursion_mean_cents": pos_mean,
        "negative_excursion_mean_cents": neg_mean,
        "pos_neg_balance_ratio": balance_ratio,
        "pos_neg_asymmetry_percent": asym_pct,
        "crest_trough_asymmetry_percent": crest_trough_asym,
        "slope_rise_fall_asymmetry_percent": slope_asym,
        "modulation_half_range_cents": half_range,
    }


# -----------------------------------------------------------------------------
# Rolling modulation shape
# -----------------------------------------------------------------------------

def compute_rolling_modulation_shape(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    times = _as_float_array(times)
    x = _as_float_array(vibrato_component_cents)
    n = min(times.size, x.size)
    times = times[:n]
    x = x[:n]

    valid_t = times[np.isfinite(times)]
    if valid_t.size < 3:
        return _empty_rolling_result()

    t0 = float(np.nanmin(valid_t))
    t1 = float(np.nanmax(valid_t))
    if t1 <= t0:
        return _empty_rolling_result()

    window_s = float(opts.get("rolling_window_s", 0.80))
    step_s = float(opts.get("rolling_step_s", 0.10))
    min_valid_fraction = float(opts.get("rolling_min_valid_fraction", 0.60))

    if window_s <= 0 or step_s <= 0:
        return _empty_rolling_result()

    centers: List[float] = []
    dom_freqs: List[float] = []
    dom_fracs: List[float] = []
    dom_band_fracs: List[float] = []
    purity_ratios: List[float] = []
    entropies: List[float] = []

    start = t0
    while start + window_s <= t1 + 1e-9:
        end = start + window_s
        center = start + 0.5 * window_s
        mask = (times >= start) & (times <= end)
        if np.sum(mask) >= 5:
            local_valid = np.isfinite(x[mask])
            if np.sum(local_valid) / max(1, np.sum(mask)) >= min_valid_fraction:
                spec = compute_modulation_spectrum(times[mask], x[mask], options=opts)
                centers.append(center)
                dom_freqs.append(_finite_or_nan(spec["dominant_mod_freq_hz"]))
                dom_fracs.append(_finite_or_nan(spec["dominant_power_fraction"]))
                dom_band_fracs.append(_finite_or_nan(spec.get("dominant_band_power_fraction", np.nan)))
                purity_ratios.append(_finite_or_nan(spec["dominant_vs_second_purity_ratio"]))
                entropies.append(_finite_or_nan(spec["modulation_spectral_entropy"]))
        start += step_s

    return {
        "rolling_centers_s": np.asarray(centers, dtype=float),
        "rolling_dominant_freq_hz": np.asarray(dom_freqs, dtype=float),
        "rolling_dominant_power_fraction": np.asarray(dom_fracs, dtype=float),
        "rolling_dominant_band_power_fraction": np.asarray(dom_band_fracs, dtype=float),
        "rolling_purity_ratio": np.asarray(purity_ratios, dtype=float),
        "rolling_spectral_entropy": np.asarray(entropies, dtype=float),
    }


def _empty_rolling_result() -> Dict[str, np.ndarray]:
    return {
        "rolling_centers_s": np.array([], dtype=float),
        "rolling_dominant_freq_hz": np.array([], dtype=float),
        "rolling_dominant_power_fraction": np.array([], dtype=float),
        "rolling_dominant_band_power_fraction": np.array([], dtype=float),
        "rolling_purity_ratio": np.array([], dtype=float),
        "rolling_spectral_entropy": np.array([], dtype=float),
    }


# -----------------------------------------------------------------------------
# Interpretation
# -----------------------------------------------------------------------------

def classify_modulation_shape(
    dominant_power_fraction: float,
    purity_ratio: float,
    spectral_entropy: float,
    waveform_similarity_mean: float,
    n_shape_cycles: int,
    options: Optional[Dict[str, Any]] = None,
    dominant_band_power_fraction: float = np.nan,
    sine_template_correlation: float = np.nan,
    sine_template_nrmse: float = np.nan,
    modulation_half_range_cents: float = np.nan,
    second_to_dominant_power_ratio: float = np.nan,
) -> Tuple[str, str, List[str]]:
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    notes: List[str] = []
    min_cycles = int(opts.get("min_cycles_for_shape", 3))

    dom = _finite_or_nan(dominant_power_fraction)
    dom_band = _finite_or_nan(dominant_band_power_fraction)
    if not np.isfinite(dom_band):
        dom_band = dom

    pur = _finite_or_nan(purity_ratio)
    ent = _finite_or_nan(spectral_entropy)
    sim = _finite_or_nan(waveform_similarity_mean)
    sine_corr = _finite_or_nan(sine_template_correlation)
    sine_nrmse = _finite_or_nan(sine_template_nrmse)
    half_range = _finite_or_nan(modulation_half_range_cents)
    second_ratio = _finite_or_nan(second_to_dominant_power_ratio)

    if n_shape_cycles < min_cycles and not np.isfinite(dom_band):
        return "insufficient_data", "low", ["Insufficient data for modulation-shape analysis."]

    min_half_range = float(opts.get("min_shape_half_range_cents", 8.0))

    if n_shape_cycles < min_cycles:
        reliability = "low"
        notes.append("Few complete cycles were available for repeated-waveform analysis.")
    elif np.isfinite(half_range) and half_range < min_half_range:
        reliability = "low"
        notes.append(
            "The modulation is very weak; shape estimates may be numerically stable but acoustically fragile."
        )
    elif n_shape_cycles < 5:
        reliability = "moderate"
    else:
        reliability = "good"

    high_sim = float(opts["high_waveform_similarity"])
    mod_sim = float(opts["moderate_waveform_similarity"])
    high_entropy = float(opts["high_spectral_entropy"])
    low_entropy = float(opts["low_spectral_entropy"])
    high_dom_band = float(opts.get("high_dominant_band_fraction", 0.80))
    high_purity = float(opts["high_purity_ratio"])
    high_sine_corr = float(opts.get("high_sine_template_correlation", 0.995))
    max_sine_nrmse = float(opts.get("max_sine_template_nrmse", 0.030))

    if reliability == "low" and np.isfinite(half_range) and half_range < min_half_range:
        label = "weak_modulation"
        notes.append("The vibrato-band modulation is below the recommended amplitude for confident shape classification.")
    elif np.isfinite(dom_band) and np.isfinite(pur) and np.isfinite(ent):
        is_sinusoidal_template = (
            np.isfinite(sine_corr)
            and np.isfinite(sine_nrmse)
            and sine_corr >= high_sine_corr
            and sine_nrmse <= max_sine_nrmse
        )

        if (
            dom_band >= high_dom_band
            and pur >= high_purity
            and ent <= low_entropy
            and is_sinusoidal_template
        ):
            label = "sinusoidal_like"
            notes.append("The modulation is concentrated around one dominant component and the repeated cycle is close to a sine wave.")
        elif np.isfinite(second_ratio) and second_ratio >= 0.15 and np.isfinite(sim) and sim >= high_sim:
            label = "multicomponent_organized"
            notes.append("The modulation is repeatable but contains a meaningful secondary component.")
        elif np.isfinite(sim) and sim >= high_sim:
            label = "regular_non_sinusoidal"
            notes.append("Cycle shape repeats consistently, but the repeated modulation is not a pure sinusoid.")
        elif np.isfinite(sim) and sim >= mod_sim and pur >= 0.60:
            label = "moderately_organized"
            notes.append("The modulation shows some repeated organization, but not strong sinusoidal purity.")
        elif ent >= high_entropy or (np.isfinite(sim) and sim < mod_sim):
            label = "complex_or_irregular"
            notes.append("The modulation spectrum and/or waveform consistency suggest complex or irregular shape.")
        else:
            label = "mixed_shape"
            notes.append("The modulation-shape descriptors are mixed; inspect the plot and CSV outputs.")
    else:
        label = "undetermined"
        notes.append("Some modulation-shape descriptors could not be computed.")

    return label, reliability, notes


# -----------------------------------------------------------------------------
# Main analysis function
# -----------------------------------------------------------------------------

def analyze_vibrato_modulation_shape(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    phase_rad: Optional[np.ndarray] = None,
    options: Optional[Dict[str, Any]] = None,
    shape_component_cents: Optional[np.ndarray] = None,
) -> ModulationShapeResult:
    """
    Analyze modulation shape from a de-drifted vibrato component in cents.

    This is the main function to call from the GUI after vibrato_dynamics.py.
    """
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    times = _as_float_array(times)
    vib = _as_float_array(vibrato_component_cents)
    if shape_component_cents is None:
        shape_vib = vib.copy()
    else:
        shape_vib = _as_float_array(shape_component_cents)
    n = min(times.size, vib.size, shape_vib.size)
    times = times[:n]
    vib = vib[:n]
    shape_vib = shape_vib[:n]

    valid_times = times[np.isfinite(times)]
    if valid_times.size >= 2:
        duration = float(np.nanmax(valid_times) - np.nanmin(valid_times))
    else:
        duration = np.nan

    # The narrow vibrato-band component is appropriate for dominant-rate
    # spectrum estimation.  Cycle shape, however, must retain harmonics above
    # the fundamental modulation band; otherwise a triangle/sawtooth is
    # artificially converted into a sine.  When supplied, the de-drifted
    # residual contour is therefore used for waveform shape and asymmetry.
    spectrum = compute_modulation_spectrum(times, vib, options=opts)
    cycles = compute_cycle_waveform_similarity(times, shape_vib, phase_rad=phase_rad, options=opts)
    # 2.1.0: asymmetry descriptors are computed over the complete cycles
    # only.  Partial cycles at the excerpt edges (and the reference-line edge
    # transient) shifted the zero line and produced 3-4% positive/negative
    # asymmetry for a pure sinusoid.
    asym_input = shape_vib
    span = cycles.get("complete_cycle_span_s")
    if bool(opts.get("asymmetry_complete_cycles_only", True)) and span is not None:
        in_span = np.isfinite(times) & (times >= span[0]) & (times < span[1])
        if np.sum(in_span & np.isfinite(shape_vib)) >= 10:
            asym_input = shape_vib[in_span]
            # With about nine samples per half-cycle at 100 Hz, the sample
            # means of positive and negative excursions depend on where the
            # grid falls in each cycle (1-3% for a pure sine).  The contour
            # is therefore evaluated on a ten-times finer cubic grid.
            ts = times[in_span]
            ok = np.isfinite(ts) & np.isfinite(asym_input)
            if np.sum(ok) >= 4 and np.all(np.diff(ts[ok]) > 0):
                upsample = max(1, int(opts.get("asymmetry_upsample_factor", 10)))
                fine_t = np.linspace(ts[ok][0], ts[ok][-1], (np.sum(ok) - 1) * upsample + 1)
                asym_input = interp1d(ts[ok], asym_input[ok], kind="cubic")(fine_t)
    asym = compute_modulation_asymmetry(asym_input)
    sine_fit = compute_sine_template_fit(cycles.get("waveform_template", np.array([], dtype=float)))

    if bool(opts.get("compute_rolling_shape", True)):
        rolling = compute_rolling_modulation_shape(times, vib, options=opts)
    else:
        rolling = _empty_rolling_result()

    label, reliability, notes = classify_modulation_shape(
        dominant_power_fraction=spectrum["dominant_power_fraction"],
        dominant_band_power_fraction=spectrum.get("dominant_band_power_fraction", np.nan),
        purity_ratio=spectrum["dominant_vs_second_purity_ratio"],
        spectral_entropy=spectrum["modulation_spectral_entropy"],
        waveform_similarity_mean=cycles["waveform_similarity_mean"],
        n_shape_cycles=cycles["n_shape_cycles"],
        sine_template_correlation=sine_fit["sine_template_correlation"],
        sine_template_nrmse=sine_fit["sine_template_nrmse"],
        modulation_half_range_cents=asym.get("modulation_half_range_cents", np.nan),
        second_to_dominant_power_ratio=spectrum["second_to_dominant_power_ratio"],
        options=opts,
    )

    # Add explicit caution so users do not confuse this with the core regularity index.
    notes.append(
        "This module describes modulation shape and sinusoidal purity; it should not be read as the whole regularity construct."
    )

    return ModulationShapeResult(
        duration_s=duration,
        reliability_label=reliability,
        shape_label=label,

        spectrum_freq_hz=spectrum["spectrum_freq_hz"],
        spectrum_power=spectrum["spectrum_power"],
        spectrum_power_norm=spectrum["spectrum_power_norm"],
        dominant_mod_freq_hz=spectrum["dominant_mod_freq_hz"],
        dominant_power=spectrum["dominant_power"],
        dominant_power_fraction=spectrum["dominant_power_fraction"],
        dominant_band_power_fraction=spectrum.get("dominant_band_power_fraction", np.nan),
        second_mod_freq_hz=spectrum["second_mod_freq_hz"],
        second_power=spectrum["second_power"],
        second_band_power_fraction=spectrum.get("second_band_power_fraction", np.nan),
        second_to_dominant_power_ratio=spectrum["second_to_dominant_power_ratio"],
        dominant_vs_second_purity_ratio=spectrum["dominant_vs_second_purity_ratio"],
        modulation_spectral_entropy=spectrum["modulation_spectral_entropy"],
        modulation_spectral_concentration=spectrum["modulation_spectral_concentration"],
        modulation_spectral_centroid_hz=spectrum["modulation_spectral_centroid_hz"],
        modulation_spectral_bandwidth_hz=spectrum["modulation_spectral_bandwidth_hz"],
        top_component_freqs_hz=spectrum["top_component_freqs_hz"],
        top_component_power_fractions=spectrum["top_component_power_fractions"],

        n_shape_cycles=cycles["n_shape_cycles"],
        waveform_similarity_mean=cycles["waveform_similarity_mean"],
        waveform_similarity_sd=cycles["waveform_similarity_sd"],
        waveform_similarity_index=cycles["waveform_similarity_index"],
        sine_template_correlation=sine_fit["sine_template_correlation"],
        sine_template_r2=sine_fit["sine_template_r2"],
        sine_template_nrmse=sine_fit["sine_template_nrmse"],
        waveform_template=cycles["waveform_template"],
        cycle_waveforms=cycles["cycle_waveforms"],

        positive_excursion_mean_cents=asym["positive_excursion_mean_cents"],
        negative_excursion_mean_cents=asym["negative_excursion_mean_cents"],
        pos_neg_balance_ratio=asym["pos_neg_balance_ratio"],
        pos_neg_asymmetry_percent=asym["pos_neg_asymmetry_percent"],
        crest_trough_asymmetry_percent=asym["crest_trough_asymmetry_percent"],
        slope_rise_fall_asymmetry_percent=asym["slope_rise_fall_asymmetry_percent"],
        modulation_half_range_cents=asym.get("modulation_half_range_cents", np.nan),

        rolling_centers_s=rolling["rolling_centers_s"],
        rolling_dominant_freq_hz=rolling["rolling_dominant_freq_hz"],
        rolling_dominant_power_fraction=rolling["rolling_dominant_power_fraction"],
        rolling_dominant_band_power_fraction=rolling.get("rolling_dominant_band_power_fraction", np.array([], dtype=float)),
        rolling_purity_ratio=rolling["rolling_purity_ratio"],
        rolling_spectral_entropy=rolling["rolling_spectral_entropy"],

        notes=notes,
    )


def analyze_modulation_shape_from_dynamics(
    dynamics_result: Any,
    options: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
    **kwargs,
) -> ModulationShapeResult:
    """
    Convenience wrapper for direct use with VibratoDynamicsResult.

    Notes
    -----
    filename is accepted only for GUI compatibility. It is not used internally.
    This keeps compatibility with GUI calls such as:

        analyze_modulation_shape_from_dynamics(
            dynamics_result=dyn_result,
            filename=file_path,
            options=shape_options,
        )

    and with older calls such as:

        analyze_modulation_shape_from_dynamics(dyn_result, options=shape_options)
    """

    # Backward/forward compatibility:
    # If someone accidentally passes filename as the second positional argument,
    # keep the module from failing.
    if options is not None and not isinstance(options, dict):
        if filename is None:
            filename = str(options)
        options = kwargs.get("options", None)

    times = getattr(dynamics_result, "times_uniform", None)
    vib = getattr(dynamics_result, "vibrato_component_cents", None)
    residual = getattr(dynamics_result, "residual_cents", None)
    phase = getattr(dynamics_result, "vibrato_phase_rad", None)

    if times is None or vib is None:
        raise ValueError(
            "dynamics_result must contain times_uniform and vibrato_component_cents."
        )

    return analyze_vibrato_modulation_shape(
        times=times,
        vibrato_component_cents=vib,
        phase_rad=phase,
        options=options,
        shape_component_cents=residual,
    )


# -----------------------------------------------------------------------------
# Export helpers
# -----------------------------------------------------------------------------

def modulation_shape_result_to_dict(result: ModulationShapeResult) -> Dict[str, Any]:
    """
    Convert scalar modulation-shape results to a CSV-friendly dictionary.

    Important
    ---------
    This function intentionally returns BOTH:

    1. legacy lowercase keys, such as:
       shape_label
       dominant_mod_freq_hz
       sine_template_correlation

    2. GUI/batch-compatible ModShape_* keys, such as:
       ModShape_ShapeLabel
       ModShape_DominantFrequency_Hz
       ModShape_SineTemplateCorrelation

    This prevents the analysis from running correctly while the GUI still shows
    "Shape: not run" or "N/A" in the Final Analysis summary.
    """

    def _scalar(value: Any) -> float:
        try:
            value = float(value)
            return value if np.isfinite(value) else np.nan
        except Exception:
            return np.nan

    def _text(value: Any, default: str = "not_available") -> str:
        if value is None:
            return default
        value = str(value).strip()
        return value if value else default

    def _join_array(values: Any) -> str:
        try:
            arr = np.asarray(values, dtype=float).ravel()
            arr = arr[np.isfinite(arr)]
            return ";".join(f"{x:.6g}" for x in arr)
        except Exception:
            return ""

    notes_text = " | ".join(str(x) for x in getattr(result, "notes", []) if str(x).strip())

    # ------------------------------------------------------------------
    # Legacy keys.
    # Keep these because older CSV workflows or batch scripts may already
    # depend on them.
    # ------------------------------------------------------------------
    legacy = {
        "shape_duration_s": _scalar(result.duration_s),
        "shape_reliability_label": _text(result.reliability_label),
        "shape_label": _text(result.shape_label),

        "dominant_mod_freq_hz": _scalar(result.dominant_mod_freq_hz),
        "dominant_power": _scalar(result.dominant_power),
        "dominant_power_fraction": _scalar(result.dominant_power_fraction),
        "dominant_band_power_fraction": _scalar(result.dominant_band_power_fraction),

        "second_mod_freq_hz": _scalar(result.second_mod_freq_hz),
        "second_power": _scalar(result.second_power),
        "second_band_power_fraction": _scalar(result.second_band_power_fraction),
        "second_to_dominant_power_ratio": _scalar(result.second_to_dominant_power_ratio),

        "dominant_vs_second_purity_ratio": _scalar(result.dominant_vs_second_purity_ratio),
        "modulation_spectral_entropy": _scalar(result.modulation_spectral_entropy),
        "modulation_spectral_concentration": _scalar(result.modulation_spectral_concentration),
        "modulation_spectral_centroid_hz": _scalar(result.modulation_spectral_centroid_hz),
        "modulation_spectral_bandwidth_hz": _scalar(result.modulation_spectral_bandwidth_hz),

        "n_shape_cycles": int(result.n_shape_cycles) if result.n_shape_cycles is not None else 0,
        "waveform_similarity_mean": _scalar(result.waveform_similarity_mean),
        "waveform_similarity_sd": _scalar(result.waveform_similarity_sd),
        "waveform_similarity_index": _scalar(result.waveform_similarity_index),

        "sine_template_correlation": _scalar(result.sine_template_correlation),
        "sine_template_r2": _scalar(result.sine_template_r2),
        "sine_template_nrmse": _scalar(result.sine_template_nrmse),

        "positive_excursion_mean_cents": _scalar(result.positive_excursion_mean_cents),
        "negative_excursion_mean_cents": _scalar(result.negative_excursion_mean_cents),
        "pos_neg_balance_ratio": _scalar(result.pos_neg_balance_ratio),
        "pos_neg_asymmetry_percent": _scalar(result.pos_neg_asymmetry_percent),
        "crest_trough_asymmetry_percent": _scalar(result.crest_trough_asymmetry_percent),
        "slope_rise_fall_asymmetry_percent": _scalar(result.slope_rise_fall_asymmetry_percent),
        "modulation_half_range_cents": _scalar(result.modulation_half_range_cents),

        "top_component_freqs_hz": _join_array(result.top_component_freqs_hz),
        "top_component_power_fractions": _join_array(result.top_component_power_fractions),

        "shape_notes": notes_text,
    }

    # ------------------------------------------------------------------
    # GUI / batch-compatible keys.
    # These are the keys expected by Final Analysis and by later exports.
    # ------------------------------------------------------------------
    modshape = {
        "ModShape_Duration_s": legacy["shape_duration_s"],
        "ModShape_ReliabilityLabel": legacy["shape_reliability_label"],
        "ModShape_ShapeLabel": legacy["shape_label"],

        # Frequency / spectrum
        "ModShape_DominantFrequency_Hz": legacy["dominant_mod_freq_hz"],
        "ModShape_DominantFreq_Hz": legacy["dominant_mod_freq_hz"],
        "ModShape_DominantModFreq_Hz": legacy["dominant_mod_freq_hz"],

        "ModShape_DominantPower": legacy["dominant_power"],
        "ModShape_DominantPowerFraction": legacy["dominant_power_fraction"],

        # Both names are intentionally kept because the GUI has used both forms.
        "ModShape_DominantBandFraction": legacy["dominant_band_power_fraction"],
        "ModShape_DominantBandPowerFraction": legacy["dominant_band_power_fraction"],

        "ModShape_SecondFrequency_Hz": legacy["second_mod_freq_hz"],
        "ModShape_SecondFreq_Hz": legacy["second_mod_freq_hz"],
        "ModShape_SecondModFreq_Hz": legacy["second_mod_freq_hz"],
        "ModShape_SecondPower": legacy["second_power"],
        "ModShape_SecondBandPowerFraction": legacy["second_band_power_fraction"],

        "ModShape_SecondToDominantPowerRatio": legacy["second_to_dominant_power_ratio"],
        "ModShape_DominantVsSecondPurityRatio": legacy["dominant_vs_second_purity_ratio"],
        "ModShape_PurityRatio": legacy["dominant_vs_second_purity_ratio"],

        "ModShape_SpectralEntropy": legacy["modulation_spectral_entropy"],
        "ModShape_SpectralConcentration": legacy["modulation_spectral_concentration"],
        "ModShape_SpectralCentroid_Hz": legacy["modulation_spectral_centroid_hz"],
        "ModShape_SpectralBandwidth_Hz": legacy["modulation_spectral_bandwidth_hz"],

        # Cycle waveform consistency
        "ModShape_ShapeCyclesUsed": legacy["n_shape_cycles"],
        "ModShape_CyclesUsed": legacy["n_shape_cycles"],
        "ModShape_WaveformSimilarityMean": legacy["waveform_similarity_mean"],
        "ModShape_WaveformSimilaritySD": legacy["waveform_similarity_sd"],
        "ModShape_WaveformSimilarityIndex": legacy["waveform_similarity_index"],

        # Sine-template fit
        "ModShape_SineTemplateCorrelation": legacy["sine_template_correlation"],
        "ModShape_SineFitR": legacy["sine_template_correlation"],
        "ModShape_SineTemplateR2": legacy["sine_template_r2"],
        "ModShape_SineTemplateNRMSE": legacy["sine_template_nrmse"],

        # Asymmetry / non-sinusoidal shape
        "ModShape_PositiveExcursionMean_cents": legacy["positive_excursion_mean_cents"],
        "ModShape_NegativeExcursionMean_cents": legacy["negative_excursion_mean_cents"],
        "ModShape_PosNegBalanceRatio": legacy["pos_neg_balance_ratio"],

        "ModShape_PosNegAsymmetry_%": legacy["pos_neg_asymmetry_percent"],
        "ModShape_PosNegAsymmetryPercent": legacy["pos_neg_asymmetry_percent"],

        "ModShape_CrestTroughAsymmetry_%": legacy["crest_trough_asymmetry_percent"],
        "ModShape_CrestTroughAsymmetryPercent": legacy["crest_trough_asymmetry_percent"],

        "ModShape_RiseFallSlopeAsymmetry_%": legacy["slope_rise_fall_asymmetry_percent"],
        "ModShape_RiseFallSlopeAsymmetryPercent": legacy["slope_rise_fall_asymmetry_percent"],

        "ModShape_HalfRange_cents": legacy["modulation_half_range_cents"],
        "ModShape_ModulationHalfRange_cents": legacy["modulation_half_range_cents"],

        # Top spectral components
        "ModShape_TopComponentFreqs_Hz": legacy["top_component_freqs_hz"],
        "ModShape_TopComponentPowerFractions": legacy["top_component_power_fractions"],

        # Notes
        "ModShape_Notes": legacy["shape_notes"],
    }

    # Return both sets.
    out = {}
    out.update(legacy)
    out.update(modshape)
    return out


def modulation_shape_spectrum_to_dataframe(result: ModulationShapeResult) -> pd.DataFrame:
    n = min(result.spectrum_freq_hz.size, result.spectrum_power.size, result.spectrum_power_norm.size)
    if n == 0:
        return pd.DataFrame(columns=["frequency_hz", "power", "power_fraction"])
    return pd.DataFrame({
        "frequency_hz": result.spectrum_freq_hz[:n],
        "power": result.spectrum_power[:n],
        "power_fraction": result.spectrum_power_norm[:n],
    })


def modulation_shape_rolling_to_dataframe(result: ModulationShapeResult) -> pd.DataFrame:
    n = min(
        result.rolling_centers_s.size,
        result.rolling_dominant_freq_hz.size,
        result.rolling_dominant_power_fraction.size,
        result.rolling_dominant_band_power_fraction.size,
        result.rolling_purity_ratio.size,
        result.rolling_spectral_entropy.size,
    )
    if n == 0:
        return pd.DataFrame(columns=[
            "time_s",
            "dominant_mod_freq_hz",
            "dominant_power_fraction",
            "dominant_band_power_fraction",
            "dominant_vs_second_purity_ratio",
            "modulation_spectral_entropy",
        ])
    return pd.DataFrame({
        "time_s": result.rolling_centers_s[:n],
        "dominant_mod_freq_hz": result.rolling_dominant_freq_hz[:n],
        "dominant_power_fraction": result.rolling_dominant_power_fraction[:n],
        "dominant_band_power_fraction": result.rolling_dominant_band_power_fraction[:n],
        "dominant_vs_second_purity_ratio": result.rolling_purity_ratio[:n],
        "modulation_spectral_entropy": result.rolling_spectral_entropy[:n],
    })


def modulation_shape_waveforms_to_dataframe(result: ModulationShapeResult) -> pd.DataFrame:
    if result.cycle_waveforms.size == 0:
        return pd.DataFrame()

    rows = []
    n_cycles, n_points = result.cycle_waveforms.shape
    phase = np.linspace(0.0, 1.0, n_points)
    for i in range(n_cycles):
        for j in range(n_points):
            rows.append({
                "cycle_index": i + 1,
                "normalized_phase": phase[j],
                "vibrato_component_cents": result.cycle_waveforms[i, j],
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def _style_ax(ax, title: str, xlabel: Optional[str] = None, ylabel: Optional[str] = None) -> None:
    ax.set_facecolor("#0a1728")
    ax.set_title(title, fontsize=12, fontweight="bold", color="#edf4ff", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color="#edf4ff")
    if ylabel:
        ax.set_ylabel(ylabel, color="#edf4ff")
    ax.tick_params(colors="#edf4ff", labelsize=9)
    ax.grid(True, alpha=0.30, color="#35506d", linestyle="--", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#365f8a")


def _add_card(fig, ax, pad_x=0.012, pad_y=0.026) -> None:
    pos = ax.get_position()
    card = FancyBboxPatch(
        (max(0.0, pos.x0 - pad_x), max(0.0, pos.y0 - pad_y)),
        min(1.0, pos.width + 2 * pad_x),
        min(1.0, pos.height + 2 * pad_y),
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=fig.transFigure,
        linewidth=1.0,
        edgecolor="#1f4f7d",
        facecolor="#0b1a2e",
        alpha=0.94,
        zorder=-10,
        clip_on=False,
    )
    fig.patches.append(card)


def plot_modulation_shape_panel(
    result: ModulationShapeResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> Optional[str]:
    """Create a report-style PNG for the modulation-shape analysis."""
    fig = plt.figure(figsize=(15.5, 10.5), facecolor="#07111f")
    gs = GridSpec(2, 2, figure=fig, left=0.06, right=0.96, top=0.88, bottom=0.08, wspace=0.24, hspace=0.34)

    fig.text(
        0.5,
        0.955,
        "Vibrato Modulation Shape Analysis",
        ha="center",
        va="top",
        fontsize=21,
        fontweight="bold",
        color="#edf4ff",
    )
    if filename:
        fig.text(0.5, 0.925, str(filename), ha="center", va="top", fontsize=10.5, color="#9fb5d6")
    fig.text(0.035, 0.965, "∿  VibratoScope", ha="left", va="top", fontsize=12.5, fontweight="bold", color="#dbeafe")

    # A. Modulation spectrum
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "Modulation spectrum", "Modulation frequency (Hz)", "Power fraction")
    if result.spectrum_freq_hz.size > 0:
        ax1.plot(result.spectrum_freq_hz, result.spectrum_power_norm, color="#38d8ff", linewidth=2.0)
        if np.isfinite(result.dominant_mod_freq_hz):
            ax1.axvline(result.dominant_mod_freq_hz, color="#35d64f", linestyle="--", linewidth=1.4, label=f"Dominant {result.dominant_mod_freq_hz:.2f} Hz")
        if np.isfinite(result.second_mod_freq_hz):
            ax1.axvline(result.second_mod_freq_hz, color="#ff4d45", linestyle="--", linewidth=1.2, label=f"Second {result.second_mod_freq_hz:.2f} Hz")
        leg = ax1.legend(loc="upper right", fontsize=8)
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color("#edf4ff")
    else:
        ax1.text(0.5, 0.5, "Spectrum not available", ha="center", va="center", transform=ax1.transAxes, color="#9fb5d6")

    # B. Rolling shape
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, "Rolling modulation shape", "Time (s)", "Value")
    if result.rolling_centers_s.size > 0:
        y_dom_roll = result.rolling_dominant_band_power_fraction if result.rolling_dominant_band_power_fraction.size > 0 else result.rolling_dominant_power_fraction
        ax2.plot(result.rolling_centers_s, y_dom_roll, color="#35d64f", linewidth=2.0, label="Dominant band fraction")
        ax2.plot(result.rolling_centers_s, result.rolling_purity_ratio, color="#38d8ff", linewidth=2.0, label="Dominant vs second")
        ax2.plot(result.rolling_centers_s, result.rolling_spectral_entropy, color="#ffb703", linewidth=2.0, label="Spectral entropy")
        ax2.set_ylim(-0.05, 1.05)
        leg = ax2.legend(loc="best", fontsize=8)
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color("#edf4ff")
    else:
        ax2.text(0.5, 0.5, "Rolling analysis not available", ha="center", va="center", transform=ax2.transAxes, color="#9fb5d6")

    # C. Cycle waveform overlay
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3, "Cycle waveform consistency", "Normalized cycle phase", "Vibrato component (cents)")
    if result.cycle_waveforms.size > 0:
        phase = np.linspace(0.0, 1.0, result.cycle_waveforms.shape[1])
        max_cycles_to_plot = min(20, result.cycle_waveforms.shape[0])
        for i in range(max_cycles_to_plot):
            ax3.plot(phase, result.cycle_waveforms[i], color="#60a5fa", alpha=0.23, linewidth=1.0)
        template_raw = np.nanmedian(result.cycle_waveforms, axis=0)
        ax3.plot(phase, template_raw, color="#ffffff", linewidth=2.4, label="Median shape")
        leg = ax3.legend(loc="best", fontsize=8)
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color("#edf4ff")
    else:
        ax3.text(0.5, 0.5, "Cycle waveforms not available", ha="center", va="center", transform=ax3.transAxes, color="#9fb5d6")

    # D. Summary text
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#0a1728")
    ax4.axis("off")
    _add_card(fig, ax4)

    lines = [
        f"Shape label: {result.shape_label}",
        f"Reliability: {result.reliability_label}",
        "",
        f"Dominant modulation frequency: {_fmt(result.dominant_mod_freq_hz, '.2f')} Hz",
        f"Dominant bin fraction: {_fmt(result.dominant_power_fraction, '.3f')}",
        f"Dominant band fraction: {_fmt(result.dominant_band_power_fraction, '.3f')}",
        f"Dominant-vs-second purity ratio: {_fmt(result.dominant_vs_second_purity_ratio, '.3f')}",
        f"Spectral entropy: {_fmt(result.modulation_spectral_entropy, '.3f')}",
        f"Waveform similarity: {_fmt(result.waveform_similarity_mean, '.3f')}",
        f"Sine-template fit: r={_fmt(result.sine_template_correlation, '.3f')}, NRMSE={_fmt(result.sine_template_nrmse, '.3f')}",
        f"Shape cycles used: {result.n_shape_cycles}",
        "",
        f"Positive/negative asymmetry: {_fmt(result.pos_neg_asymmetry_percent, '.1f')} %",
        f"Crest/trough asymmetry: {_fmt(result.crest_trough_asymmetry_percent, '.1f')} %",
        f"Rise/fall slope asymmetry: {_fmt(result.slope_rise_fall_asymmetry_percent, '.1f')} %",
        f"Half-range: {_fmt(result.modulation_half_range_cents, '.1f')} ¢",
        "",
        "Interpretation note:",
        "This describes modulation shape and sinusoidal purity, not the entire vibrato regularity construct.",
    ]

    y = 0.96
    for line in lines:
        size = 11 if line.endswith(":") or line.startswith("Shape label") else 9.6
        weight = "bold" if line.startswith("Shape label") or line.endswith(":") else "normal"
        ax4.text(0.04, y, line, ha="left", va="top", transform=ax4.transAxes, fontsize=size, color="#edf4ff", fontweight=weight)
        y -= 0.057 if line else 0.035

    for ax in [ax1, ax2, ax3]:
        _add_card(fig, ax)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path


def _fmt(value: Any, fmt: str = ".2f") -> str:
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return format(value, fmt)
    except Exception:
        return "N/A"
