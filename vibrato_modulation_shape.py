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

Version 2.2.0 (audit corrections)
---------------------------------
* The spectrum, the rolling track and the cycle shape are computed on the
  de-drifted contour (not band-passed), in a band that reaches 3.5 x the
  vibrato rate, so harmonics 2 and 3 of the rate are measured.
* Every spectral band follows the main lobe of the analysis window; window
  leakage is no longer reported as a second component.
* Cycles are cut at the phase of the fundamental, resampled uniformly in
  time, and cycles within edge_guard_s of the excerpt ends are excluded.
* Harmonic amplitudes of the mean cycle (H2/H1, H3/H1, distortion and its
  noise floor) are reported; asymmetries are signed and taken from the
  harmonic model of the mean cycle; waveform similarity is leave-one-out.
* Labels are decided by cycle repeatability and harmonic distortion, not by
  spectral purity (which also responds to rate variation and F0 noise).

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
    "asymmetry_complete_cycles_only": True,   # unused since 2.2.0 (kept for compatibility)
    "asymmetry_upsample_factor": 10,          # unused since 2.2.0 (kept for compatibility)

    # 2.2.0: analysis band = [min_mod_freq_hz, max(max_mod_freq_hz,
    # harmonic_band_factor x dominant frequency)], at most 0.45 fs.
    "harmonic_band_factor": 3.5,
    # "shape" = de-drifted contour (keeps harmonics); "vibrato_band" = the
    # band-passed component used before 2.2.0.
    "spectrum_source": "shape",
    # A second component must exceed this multiple of the highest window
    # side lobe (Hann: 3 x 7.1e-4 = -27 dB re. the dominant peak).
    "second_leakage_margin": 3.0,

    # Rolling spectrum
    "compute_rolling_shape": True,
    "rolling_window_s": 0.80,
    "rolling_step_s": 0.10,
    "rolling_min_valid_fraction": 0.60,
    # 2.2.0: the rolling window is never shorter than this many vibrato
    # periods (a Hann window needs > 4 periods to separate harmonic 2).
    "rolling_min_periods": 6.0,

    # Cycle-shape analysis
    "cycle_points": 100,
    "min_cycles_for_shape": 3,
    "min_samples_per_cycle": 5,
    # 2.2.0: cycles closer than this to either end of the excerpt are not
    # used (transient of the reference pitch line).
    "edge_guard_s": 0.5,
    # "fundamental": cycle boundaries from the phase of the 0.5-1.5 x rate
    # component of the analysed contour; "supplied": use the given phase.
    "cycle_phase_source": "fundamental",
    "max_harmonics": 5,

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
    # Applied to the amplitude of the fundamental of the mean cycle.
    "min_shape_half_range_cents": 8.0,
    # 2.2.0: harmonic distortion (sqrt(sum A_k^2, k>=2) / A_1) below which
    # the mean cycle is called sinusoidal.
    "max_sinusoidal_thd": 0.05,
    # Mean-cycle descriptors are reported only above this leave-one-out
    # similarity (None -> moderate_waveform_similarity).
    "min_similarity_for_shape": 0.55,
    # Presence test: between the moderate and the high similarity threshold
    # a dominant main-lobe power fraction below this value means that no
    # periodic vibrato dominates the contour.
    "min_dominant_band_fraction_for_shape": 0.35,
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
        "Duration of the rolling window used for local modulation-shape analysis. "
        "It is lengthened to at least six vibrato periods when shorter."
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
    analysis_band_high_hz: float = np.nan
    mainlobe_halfwidth_hz: float = np.nan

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
    model_cycle_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    edge_guard_s: float = np.nan

    # Harmonic model of the mean cycle (2.2.0); ratios are amplitude ratios
    # to the fundamental, corrected for noise bias.
    fundamental_amplitude_cents: float = np.nan
    harmonics_used: int = 0
    harmonic2_amplitude_ratio: float = np.nan
    harmonic2_phase_rad: float = np.nan
    harmonic3_amplitude_ratio: float = np.nan
    harmonic_distortion_thd: float = np.nan
    harmonic_distortion_noise_floor: float = np.nan
    rise_fraction: float = np.nan

    # Asymmetry descriptors (signed since 2.2.0; see _cycle_harmonic_model)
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
    rolling_window_s_used: float = np.nan
    rolling_window_periods: float = np.nan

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
# Window helpers (2.2.0)
# -----------------------------------------------------------------------------

def _window_leakage_properties(win: np.ndarray, fs: float) -> Dict[str, float]:
    """
    Main-lobe half-width (Hz), RMS width of the main lobe (Hz) and highest
    side-lobe power relative to the peak, measured on the window itself.

    For a Hann window of duration T these are 2/T, about 0.53/T and
    7.1e-4 (-31.5 dB).  Every frequency band used by the spectrum
    descriptors is scaled with these values, so that the descriptors do not
    change with the excerpt duration for the same modulation.
    """
    n = int(win.size)
    pad = 16
    w_spec = np.abs(np.fft.rfft(win, n=pad * n)) ** 2
    df = float(fs) / float(pad * n)
    rising = np.where(np.diff(w_spec) > 0)[0]
    null = int(rising[0]) if rising.size else int(w_spec.size - 1)
    null = max(null, 1)
    f = np.arange(null + 1, dtype=float) * df
    main = w_spec[: null + 1]
    rms = float(np.sqrt(np.sum(f ** 2 * main) / np.sum(main)))
    side = float(np.max(w_spec[null:]) / w_spec[0]) if null < w_spec.size - 1 else 0.0
    return {"halfwidth_hz": float(null * df), "rms_hz": rms, "sidelobe_ratio": side}


# -----------------------------------------------------------------------------
# Spectrum analysis
# -----------------------------------------------------------------------------

def compute_modulation_spectrum(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute the modulation spectrum of a de-drifted F0 contour in cents.

    2.2.0 definitions
    -----------------
    * The dominant component is searched between min_mod_freq_hz and
      max_mod_freq_hz.  The analysis band then extends up to
      harmonic_band_factor x dominant frequency (at most 0.45 fs), so that
      harmonics 2 and 3 of the vibrato rate are inside the band.
    * All bands follow the main lobe of the analysis window (half-width
      2/T for the Hann window): the dominant band is the main lobe of the
      dominant peak, and a "second" component is accepted only if it is a
      local maximum outside 1.5 main-lobe half-widths and above the window
      side-lobe level.  If nothing qualifies, the second frequency, power and
      band fraction are NaN and the second-to-dominant ratio is 0 (purity 1);
      if the excerpt is too short for any search, the ratio and the purity
      are NaN as well.
    * dominant_power_fraction is the main-lobe band fraction (identical to
      dominant_band_power_fraction).  The former single-bin fraction changed
      with the zero-padding factor.
    * Spectral entropy uses bins one main lobe wide, centred on the dominant
      frequency: 0 for a single sinusoid at any rate and duration, 1 for a
      flat spectrum over the analysis band.
    * Spectral bandwidth is corrected for the width of the window main lobe.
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

    t0 = float(t[0])
    t1 = float(t[-1])
    if t1 <= t0:
        return _empty_spectrum_result()

    # 2.1.0: exact 1/fs spacing.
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
    leak = _window_leakage_properties(np.asarray(win, dtype=float), fs)
    lobe_hw = float(leak["halfwidth_hz"])

    yw = y_uniform * win

    zero_pad_factor = max(1, int(opts.get("zero_pad_factor", 8)))
    n_fft = int(2 ** np.ceil(np.log2(max(yw.size * zero_pad_factor, 8))))

    spec = np.fft.rfft(yw, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(spec) ** 2
    df = float(freqs[1] - freqs[0])

    low = float(opts["min_mod_freq_hz"])
    high = float(opts["max_mod_freq_hz"])

    # Dominant component: searched in the vibrato band only.
    vib_band = np.isfinite(power) & (freqs >= low) & (freqs <= high)
    if np.sum(vib_band) < 3:
        return _empty_spectrum_result()
    vib_idx = np.where(vib_band)[0]
    dom_bin = int(vib_idx[np.argmax(power[vib_idx])])
    dom_freq = float(freqs[dom_bin])
    dom_power = float(power[dom_bin])
    if not np.isfinite(dom_power) or dom_power <= 0:
        return _empty_spectrum_result()
    # 2.1.0: quadratic interpolation of the log-power peak (QIFFT).
    if bool(opts.get("interpolate_dominant_peak", True)) and 0 < dom_bin < power.size - 1:
        a, b, c = np.log(np.maximum(power[dom_bin - 1:dom_bin + 2], 1e-300))
        denom = a - 2.0 * b + c
        if np.isfinite(denom) and denom < 0:
            offset = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
            dom_freq = float(dom_freq + offset * df)

    # 2.2.0: analysis band relative to the vibrato rate, so that harmonics 2
    # and 3 are not cut off.
    harmonic_factor = _finite_or_nan(opts.get("harmonic_band_factor", 3.5))
    high_eff = high
    if np.isfinite(harmonic_factor) and harmonic_factor > 0:
        high_eff = max(high, harmonic_factor * dom_freq)
    high_eff = float(max(min(high_eff, 0.45 * fs), min(high, 0.5 * fs)))

    band = np.isfinite(freqs) & (freqs >= low) & (freqs <= high_eff) & np.isfinite(power)
    f_band = freqs[band]
    p_band = power[band].astype(float)
    total = float(np.sum(p_band))
    if f_band.size < 3 or not np.isfinite(total) or total <= 0:
        return _empty_spectrum_result()
    p_norm = p_band / total

    # Dominant band = main lobe of the dominant peak.
    band_halfwidth_hz = _finite_or_nan(opts.get("dominant_band_halfwidth_hz", 0.50))
    if not np.isfinite(band_halfwidth_hz) or band_halfwidth_hz <= 0:
        band_halfwidth_hz = 0.50
    band_halfwidth_hz = max(band_halfwidth_hz, lobe_hw)
    dom_band_mask = np.abs(f_band - dom_freq) <= band_halfwidth_hz
    dominant_band_fraction = float(np.sum(p_norm[dom_band_mask]))
    dom_fraction = dominant_band_fraction

    # Second independent component: local maximum outside the main lobe of
    # the dominant peak and above the side-lobe (leakage) level.
    exclude_hz = max(float(opts.get("exclude_near_dominant_hz", 0.60)), 1.5 * lobe_hw)
    leakage_floor = float(opts.get("second_leakage_margin", 3.0)) * max(float(leak["sidelobe_ratio"]), 1e-6)
    search_mask = np.abs(f_band - dom_freq) >= exclude_hz
    searchable = float(np.sum(search_mask)) * df >= 2.0 * lobe_hw

    sec_freq = np.nan
    sec_power = np.nan
    second_band_fraction = np.nan
    second_to_dom = np.nan
    purity_ratio = np.nan
    peaks, _ = find_peaks(p_band)
    if searchable:
        cand = [int(i) for i in peaks if search_mask[i] and p_band[i] >= leakage_floor * dom_power]
        if cand:
            sec_idx = cand[int(np.argmax(p_band[cand]))]
            sec_freq = float(f_band[sec_idx])
            sec_power = float(p_band[sec_idx])
            sec_band_mask = (np.abs(f_band - sec_freq) <= band_halfwidth_hz) & (~dom_band_mask)
            second_band_fraction = float(np.sum(p_norm[sec_band_mask]))
            second_to_dom = float(second_band_fraction / dominant_band_fraction)
            purity_ratio = float(dominant_band_fraction / (dominant_band_fraction + second_band_fraction))
        else:
            # The band was searched and holds nothing above the leakage level.
            second_to_dom = 0.0
            purity_ratio = 1.0

    # Normalized spectral entropy on bins one main lobe wide, centred on the
    # dominant frequency.
    entropy_bin_width = _finite_or_nan(opts.get("entropy_bin_width_hz", 0.50))
    if not np.isfinite(entropy_bin_width) or entropy_bin_width <= 0:
        entropy_bin_width = 0.50
    entropy_bin_width = max(entropy_bin_width, 2.0 * lobe_hw)
    k_lo = int(np.floor((low - dom_freq) / entropy_bin_width - 0.5))
    k_hi = int(np.ceil((high_eff - dom_freq) / entropy_bin_width + 0.5))
    edges = dom_freq + (np.arange(k_lo, k_hi + 1, dtype=float) + 0.5) * entropy_bin_width
    edges = np.unique(np.clip(edges, low, high_eff))
    entropy = np.nan
    if edges.size >= 3:
        hist, _ = np.histogram(f_band, bins=edges, weights=p_band)
        if np.sum(hist) > 0:
            p_entropy = hist / np.sum(hist)
            p_safe = p_entropy[p_entropy > 0]
            entropy = float(-np.sum(p_safe * np.log(p_safe)) / np.log(hist.size))
            entropy = float(np.clip(entropy, 0.0, 1.0))
    concentration = float(1.0 - entropy) if np.isfinite(entropy) else np.nan

    centroid = float(np.sum(f_band * p_norm))
    raw_var = float(np.sum(((f_band - centroid) ** 2) * p_norm))
    # Width that one sinusoid at the dominant frequency would show in this
    # band because of the window alone; removed from the variance.
    win_power = np.abs(np.fft.rfft(win, n=n_fft)) ** 2
    offsets = np.abs(f_band - dom_freq)
    win_at = np.interp(offsets, np.arange(win_power.size, dtype=float) * df, win_power)
    win_var = float(np.sum(offsets ** 2 * win_at) / np.sum(win_at)) if np.sum(win_at) > 0 else 0.0
    bandwidth = float(np.sqrt(max(raw_var - win_var, 0.0)))

    # Top components: local maxima above the leakage level, each described by
    # the power fraction of its own main lobe.
    top_n = max(1, int(opts.get("top_n_components", 5)))
    dom_local = int(np.argmin(np.abs(f_band - dom_freq)))
    order = [int(i) for i in peaks[np.argsort(p_band[peaks])[::-1]] if p_band[i] >= leakage_floor * dom_power]
    selected: List[int] = [dom_local]
    for idx in order:
        if len(selected) >= top_n:
            break
        if all(abs(f_band[idx] - f_band[j]) >= exclude_hz for j in selected):
            selected.append(int(idx))
    top_freqs = np.asarray([dom_freq] + [f_band[i] for i in selected[1:]], dtype=float)
    top_fracs = np.asarray(
        [float(np.sum(p_norm[np.abs(f_band - f_band[i]) <= band_halfwidth_hz])) for i in selected],
        dtype=float,
    )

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
        "analysis_band_low_hz": low,
        "analysis_band_high_hz": high_eff,
        "mainlobe_halfwidth_hz": lobe_hw,
        "spectrum_duration_s": float(n_uniform / fs),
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
        "analysis_band_low_hz": np.nan,
        "analysis_band_high_hz": np.nan,
        "mainlobe_halfwidth_hz": np.nan,
        "spectrum_duration_s": np.nan,
    }


# -----------------------------------------------------------------------------
# Cycle waveform shape
# -----------------------------------------------------------------------------

def _fundamental_phase(y: np.ndarray, fs: float, f0_hz: float, taper_s: float = 0.0) -> Optional[np.ndarray]:
    """
    Unwrapped phase of the fundamental modulation component.

    The contour is restricted to 0.5-1.5 x f0 (raised-cosine edges, zero
    phase) before the analytic signal is formed.  Harmonics and broadband
    F0 noise therefore do not move the cycle boundaries.  The first and last
    taper_s seconds (the edge guard, where no cycle is used) are faded with a
    raised cosine so that the excerpt ends and the reference-line transient
    do not ring into the retained cycles; a taper changes the amplitude of
    the analytic signal there, not its phase.
    """
    if not (np.isfinite(fs) and np.isfinite(f0_hz)) or f0_hz <= 0 or y.size < 8:
        return None
    n = int(y.size)
    y0 = y - np.mean(y)
    ramp = int(min(max(float(taper_s), 1.0 / f0_hz) * fs, n // 4))
    if ramp >= 2:
        fade = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp, dtype=float) + 0.5) / ramp)
        y0 = y0.copy()
        y0[:ramp] *= fade
        y0[-ramp:] *= fade[::-1]
    spec = np.fft.fft(y0)
    f = np.fft.fftfreq(n, d=1.0 / fs)
    gain = np.zeros(n, dtype=float)
    lo0, lo1, hi1, hi0 = 0.5 * f0_hz, 0.65 * f0_hz, 1.35 * f0_hz, 1.5 * f0_hz
    pos = f > 0
    fp = f[pos]
    g = np.zeros(fp.size, dtype=float)
    g[(fp >= lo1) & (fp <= hi1)] = 1.0
    rise = (fp > lo0) & (fp < lo1)
    fall = (fp > hi1) & (fp < hi0)
    g[rise] = 0.5 - 0.5 * np.cos(np.pi * (fp[rise] - lo0) / (lo1 - lo0))
    g[fall] = 0.5 + 0.5 * np.cos(np.pi * (fp[fall] - hi1) / (hi0 - hi1))
    gain[pos] = 2.0 * g
    analytic = np.fft.ifft(spec * gain)
    if not np.any(np.abs(analytic) > 0):
        return None
    return np.unwrap(np.angle(analytic))


def compute_cycle_waveform_similarity(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    phase_rad: Optional[np.ndarray] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Cut the contour into cycles and describe the repeated cycle shape.

    2.2.0 definitions
    -----------------
    * Cycle boundaries are the 2 pi crossings of the phase of the fundamental
      component (0.5-1.5 x dominant frequency); phase 0 is the crest of the
      fundamental.  A supplied phase is used only with
      cycle_phase_source="supplied" or when no dominant frequency exists.
    * Each cycle is resampled uniformly in TIME between its two boundaries
      (cubic).  Resampling uniformly in the instantaneous phase of a signal
      that contains harmonics removed part of those harmonics.
    * Cycles closer than edge_guard_s to either end of the excerpt are not
      used: the reference line (and so the de-drifted contour) is wrong there.
    * Similarity is leave-one-out: each cycle is correlated with the median
      of the OTHER cycles.  The index is 100 x max(mean r, 0).
    * Harmonics 1..K of the cycle are measured per cycle (K limited by the
      contour sampling rate), referred to the phase of the fundamental and
      averaged; ratios are corrected for the noise bias with the standard
      error across cycles.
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
    fs = _safe_sampling_rate(t)

    f0_hint = _finite_or_nan(opts.get("_fundamental_hz", np.nan))
    if not np.isfinite(f0_hint):
        f0_hint = _finite_or_nan(compute_modulation_spectrum(t, y_fill, options=opts)["dominant_mod_freq_hz"])

    guard = _finite_or_nan(opts.get("edge_guard_s", 0.5))
    if not np.isfinite(guard) or guard < 0:
        guard = 0.5

    ph = None
    source = str(opts.get("cycle_phase_source", "fundamental")).strip().lower()
    if source != "supplied" and np.all(np.isfinite(t)):
        ph = _fundamental_phase(y_fill, fs, f0_hint, taper_s=guard)
    if ph is None and phase_rad is not None:
        ph_in = _as_float_array(phase_rad)
        if ph_in.size == n and np.any(np.isfinite(ph_in)):
            ph = np.unwrap(_nan_interp_1d(ph_in))
    if ph is None:
        try:
            ph = np.unwrap(np.angle(hilbert(y_fill - np.nanmean(y_fill))))
        except Exception:
            return _empty_cycle_shape_result(opts)

    finite_phase = np.isfinite(ph) & np.isfinite(t) & np.isfinite(y_fill)
    if np.sum(finite_phase) < 10:
        return _empty_cycle_shape_result(opts)

    t = t[finite_phase]
    y_fill = y_fill[finite_phase]
    ph = ph[finite_phase]

    k_start = int(np.ceil(ph[0] / (2.0 * np.pi)))
    k_end = int(np.floor(ph[-1] / (2.0 * np.pi)))
    if k_end <= k_start:
        return _empty_cycle_shape_result(opts)
    targets = np.arange(k_start, k_end + 1, dtype=float) * 2.0 * np.pi

    order = np.argsort(ph, kind="stable")
    ph_sorted = ph[order]
    t_sorted = t[order]
    keep = np.ones_like(ph_sorted, dtype=bool)
    keep[1:] = np.diff(ph_sorted) > 1e-9
    ph_sorted = ph_sorted[keep]
    t_sorted = t_sorted[keep]
    if ph_sorted.size < 4 or t.size < 4:
        return _empty_cycle_shape_result(opts)

    try:
        boundary_times = np.interp(targets, ph_sorted, t_sorted)
        time_to_signal = interp1d(t, y_fill, kind="cubic", bounds_error=False, fill_value=np.nan, assume_sorted=True)
    except Exception:
        return _empty_cycle_shape_result(opts)

    cycle_points = max(25, int(opts.get("cycle_points", 100)))
    min_samples_per_cycle = max(3, int(opts.get("min_samples_per_cycle", 5)))
    t_first = float(t[0]) + guard
    t_last = float(t[-1]) - guard

    cycles: List[np.ndarray] = []
    periods: List[float] = []
    starts: List[float] = []
    frac = np.arange(cycle_points, dtype=float) / float(cycle_points)

    for i in range(len(boundary_times) - 1):
        c0 = float(boundary_times[i])
        c1 = float(boundary_times[i + 1])
        if not np.isfinite(c0) or not np.isfinite(c1) or c1 <= c0:
            continue
        if c0 < t_first - 1e-9 or c1 > t_last + 1e-9:
            continue
        if np.isfinite(fs) and (c1 - c0) * fs < min_samples_per_cycle:
            continue
        cy = np.asarray(time_to_signal(c0 + (c1 - c0) * frac), dtype=float)
        if not np.all(np.isfinite(cy)):
            continue
        cycles.append(cy)
        periods.append(c1 - c0)
        starts.append(c0)

    out = _empty_cycle_shape_result(opts)
    out["edge_guard_s"] = float(guard)
    min_cycles = int(opts.get("min_cycles_for_shape", 3))
    out["n_shape_cycles"] = int(len(cycles))
    if len(cycles) < min_cycles:
        return out

    cycle_matrix = np.vstack(cycles)
    periods_arr = np.asarray(periods, dtype=float)
    complete_span = (float(starts[0]), float(starts[-1] + periods[-1]))
    centred = cycle_matrix - np.mean(cycle_matrix, axis=1, keepdims=True)
    zcycles = np.vstack([_zscore_cycle(c) for c in centred])
    template = np.nanmedian(zcycles, axis=0)

    # Leave-one-out similarity.
    n_cyc = zcycles.shape[0]
    corrs = []
    for i in range(n_cyc):
        others = np.delete(zcycles, i, axis=0)
        corrs.append(_corr_safe(zcycles[i], np.nanmedian(others, axis=0)))
    corrs = np.asarray(corrs, dtype=float)
    corrs = corrs[np.isfinite(corrs)]
    if corrs.size == 0:
        sim_mean = sim_sd = sim_index = np.nan
    else:
        sim_mean = float(np.mean(corrs))
        sim_sd = float(np.std(corrs, ddof=1)) if corrs.size > 1 else np.nan
        sim_index = float(np.clip(sim_mean, 0.0, 1.0) * 100.0)

    out.update({
        "waveform_similarity_mean": sim_mean,
        "waveform_similarity_sd": sim_sd,
        "waveform_similarity_index": sim_index,
        "waveform_template": template,
        "cycle_waveforms": cycle_matrix,
        "cycle_periods_s": periods_arr,
        "complete_cycle_span_s": complete_span,
    })
    out.update(_cycle_harmonic_model(centred, periods_arr, fs, opts))
    return out


def _cycle_harmonic_model(centred: np.ndarray, periods_s: np.ndarray, fs: float, opts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Harmonic description of the mean cycle and the shape descriptors derived
    from it.

    Model: x(theta) = sum_k A_k cos(k theta + phi_k), theta = 0 at the crest
    of the fundamental (phi_1 = 0).

    Sign conventions (all percentages are signed)
    ---------------------------------------------
    crest_trough_asymmetry_percent  = (crest - |trough|) / mean of both x 100;
        positive when the upward excursion is larger than the downward one.
    pos_neg_asymmetry_percent       = (mean of x > 0 - mean of |x < 0|) / mean
        of both x 100, about the cycle mean; positive when the part above the
        mean is higher (and therefore shorter) than the part below.
    rise_fraction                   = rise time / (rise time + fall time),
        both between 10 % and 90 % of the trough-to-crest range; 0.5 is
        symmetric, > 0.5 means a slow rise and a fast fall.
    slope_rise_fall_asymmetry_percent = (rise slope - fall slope) / mean of
        both x 100 = 200 (1 - 2 rise_fraction); positive when the rise is
        faster than the fall.
    """
    res = _empty_harmonic_model()
    n_cyc, n_pts = centred.shape
    mean_period = float(np.mean(periods_s)) if periods_s.size else np.nan
    if not np.isfinite(mean_period) or mean_period <= 0:
        return res
    f_cycle = 1.0 / mean_period
    k_max = int(opts.get("max_harmonics", 5))
    if np.isfinite(fs) and fs > 0:
        k_max = min(k_max, int(np.floor(0.45 * fs / f_cycle)))
    k_max = min(k_max, n_pts // 2 - 1)
    if k_max < 1:
        return res

    coef = np.fft.rfft(centred, axis=1)[:, 1:k_max + 1] * (2.0 / n_pts)
    phi1 = np.angle(coef[:, 0])
    ks = np.arange(1, k_max + 1, dtype=float)
    rot = coef * np.exp(-1j * np.outer(phi1, ks))
    mean_c = np.mean(rot, axis=0)
    if n_cyc > 1:
        se2 = np.sum(np.abs(rot - mean_c) ** 2, axis=0) / float(n_cyc * (n_cyc - 1))
    else:
        se2 = np.full(k_max, np.nan)
    a1 = float(np.abs(mean_c[0]))
    res["fundamental_amplitude_cents"] = a1
    res["harmonics_used"] = int(k_max)
    res["harmonic_amplitudes_cents"] = np.abs(mean_c)
    res["harmonic_phases_rad"] = np.angle(mean_c)
    if a1 <= 1e-9 or k_max < 2:
        return res

    debiased = np.maximum(np.abs(mean_c[1:]) ** 2 - np.nan_to_num(se2[1:], nan=0.0), 0.0)
    res["harmonic2_amplitude_ratio"] = float(np.sqrt(debiased[0]) / a1)
    res["harmonic2_phase_rad"] = float(np.angle(mean_c[1])) if debiased[0] > 0 else np.nan
    if k_max >= 3:
        res["harmonic3_amplitude_ratio"] = float(np.sqrt(debiased[1]) / a1)
    res["harmonic_distortion_thd"] = float(np.sqrt(np.sum(debiased)) / a1)
    res["harmonic_distortion_noise_floor"] = (
        float(np.sqrt(np.sum(se2[1:])) / a1) if np.all(np.isfinite(se2[1:])) else np.nan
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False)
    model = np.real(np.exp(1j * np.outer(theta, ks)) @ mean_c)
    res["model_cycle_cents"] = np.real(
        np.exp(1j * np.outer(2.0 * np.pi * np.arange(n_pts) / n_pts, ks)) @ mean_c
    )
    crest = float(np.max(model))
    trough = float(-np.min(model))
    if crest > 0 and trough > 0:
        res["crest_trough_asymmetry_percent"] = float((crest - trough) / ((crest + trough) / 2.0) * 100.0)
        rise_fraction = _rise_fraction_10_90(model)
        res["rise_fraction"] = rise_fraction
        if np.isfinite(rise_fraction):
            res["slope_rise_fall_asymmetry_percent"] = float(200.0 * (1.0 - 2.0 * rise_fraction))
    # Mean height of the part above / below the cycle mean.  The time spent
    # above the mean is taken with interpolated zero crossings.
    nxt = np.roll(model, -1)
    both_pos = (model >= 0) & (nxt >= 0)
    both_neg = (model < 0) & (nxt < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        partial = np.maximum(model, nxt) / (np.abs(model) + np.abs(nxt))
    above = np.where(both_pos, 1.0, np.where(both_neg, 0.0, partial))
    duty = float(np.mean(above))
    if 0.0 < duty < 1.0:
        pos_mean = float(np.mean(np.maximum(model, 0.0)) / duty)
        neg_mean = float(np.mean(np.maximum(-model, 0.0)) / (1.0 - duty))
        if pos_mean > 0 and neg_mean > 0:
            res["positive_excursion_mean_cents"] = pos_mean
            res["negative_excursion_mean_cents"] = neg_mean
            res["pos_neg_balance_ratio"] = float(pos_mean / neg_mean)
            res["pos_neg_asymmetry_percent"] = float((pos_mean - neg_mean) / ((pos_mean + neg_mean) / 2.0) * 100.0)
    return res


def _rise_fraction_10_90(model: np.ndarray) -> float:
    """
    Rise time / (rise time + fall time) of one model cycle, both measured
    between 10 % and 90 % of the trough-to-crest range.

    The 10-90 % levels are used instead of the instants of the extrema
    because the extrema of a band-limited or noisy cycle are flat and their
    position is poorly defined, whereas the flanks are steep.
    """
    m = np.asarray(model, dtype=float)
    if m.size < 20 or not np.all(np.isfinite(m)):
        return np.nan
    m = np.roll(m, -int(np.argmin(m)))            # start at the trough
    i_crest = int(np.argmax(m))
    lo = m[0] + 0.10 * (m[i_crest] - m[0])
    hi = m[0] + 0.90 * (m[i_crest] - m[0])
    rising = m[: i_crest + 1]
    falling = np.append(m[i_crest:], m[0])
    if rising.size < 3 or falling.size < 3 or not (m[i_crest] > m[0]):
        return np.nan

    def _first_crossing(seg: np.ndarray, level: float, upward: bool) -> float:
        hit = np.where(seg >= level)[0] if upward else np.where(seg <= level)[0]
        if hit.size == 0:
            return np.nan
        j = int(hit[0])
        if j == 0:
            return 0.0
        d = seg[j] - seg[j - 1]
        return float(j - 1 + (level - seg[j - 1]) / d) if d != 0 else float(j)

    rise = _first_crossing(rising, hi, True) - _first_crossing(rising, lo, True)
    fall = _first_crossing(falling, lo, False) - _first_crossing(falling, hi, False)
    if not (np.isfinite(rise) and np.isfinite(fall)) or rise <= 0 or fall <= 0:
        return np.nan
    return float(rise / (rise + fall))


def _empty_harmonic_model() -> Dict[str, Any]:
    return {
        "fundamental_amplitude_cents": np.nan,
        "harmonics_used": 0,
        "harmonic_amplitudes_cents": np.array([], dtype=float),
        "harmonic_phases_rad": np.array([], dtype=float),
        "harmonic2_amplitude_ratio": np.nan,
        "harmonic2_phase_rad": np.nan,
        "harmonic3_amplitude_ratio": np.nan,
        "harmonic_distortion_thd": np.nan,
        "harmonic_distortion_noise_floor": np.nan,
        "model_cycle_cents": np.array([], dtype=float),
        "crest_trough_asymmetry_percent": np.nan,
        "rise_fraction": np.nan,
        "slope_rise_fall_asymmetry_percent": np.nan,
        "positive_excursion_mean_cents": np.nan,
        "negative_excursion_mean_cents": np.nan,
        "pos_neg_balance_ratio": np.nan,
        "pos_neg_asymmetry_percent": np.nan,
    }


def _empty_cycle_shape_result(opts: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "n_shape_cycles": 0,
        "waveform_similarity_mean": np.nan,
        "waveform_similarity_sd": np.nan,
        "waveform_similarity_index": np.nan,
        "waveform_template": np.array([], dtype=float),
        "cycle_waveforms": np.empty((0, int(opts.get("cycle_points", 100))), dtype=float),
        "cycle_periods_s": np.array([], dtype=float),
        "complete_cycle_span_s": None,
        "edge_guard_s": np.nan,
    }
    out.update(_empty_harmonic_model())
    return out


def compute_sine_template_fit(waveform_template: np.ndarray) -> Dict[str, float]:
    """
    Compare the median cycle template with the best-fitting sinusoid.

    A stable triangular or asymmetric cycle can have high waveform consistency
    but lower sine-template similarity.  The template is an average over
    cycles, so these values describe the repeatable part of the cycle only;
    analyze_vibrato_modulation_shape reports them as NaN when the cycles do
    not repeat (waveform similarity below min_similarity_for_shape).
    """
    y = _as_float_array(waveform_template)
    y = y[np.isfinite(y)]
    nan_out = {
        "sine_template_correlation": np.nan,
        "sine_template_r2": np.nan,
        "sine_template_nrmse": np.nan,
    }
    if y.size < 12:
        return nan_out

    y = y - np.nanmean(y)
    phase = 2.0 * np.pi * np.arange(y.size, dtype=float) / float(y.size)
    X = np.column_stack([np.sin(phase), np.cos(phase), np.ones_like(phase)])
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
    except Exception:
        return nan_out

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
    """
    Sample-based asymmetry descriptors of a contour around its zero line.

    Kept for direct use on clean signals.  Since 2.2.0 the percentages are
    SIGNED (see _cycle_harmonic_model for the conventions) and the main
    analysis takes the asymmetries from the harmonic model of the mean cycle:
    the sample-to-sample slope measure computed here loses more than half of
    a real asymmetry with 5 cents of F0 noise and changes with the contour
    sampling rate.  modulation_half_range_cents is half the 5th-95th
    percentile range (0.988 x the half-extent of a pure sinusoid).
    """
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

    p95 = float(np.nanpercentile(x, 95))
    p05 = float(np.nanpercentile(x, 5))
    half_range = 0.5 * (p95 - p05)

    pos = x[x > 0]
    neg = np.abs(x[x < 0])
    pos_mean = float(np.nanmean(pos)) if pos.size > 0 else np.nan
    neg_mean = float(np.nanmean(neg)) if neg.size > 0 else np.nan
    if np.isfinite(pos_mean) and np.isfinite(neg_mean) and (pos_mean + neg_mean) > 0 and neg_mean > 0:
        balance_ratio = float(pos_mean / neg_mean)
        asym_pct = float((pos_mean - neg_mean) / ((pos_mean + neg_mean) / 2.0) * 100.0)
    else:
        balance_ratio = np.nan
        asym_pct = np.nan

    if (abs(p95) + abs(p05)) > 0:
        crest_trough_asym = float((abs(p95) - abs(p05)) / ((abs(p95) + abs(p05)) / 2.0) * 100.0)
    else:
        crest_trough_asym = np.nan

    dx = np.diff(x)
    rise = dx[dx > 0]
    fall = np.abs(dx[dx < 0])
    rise_mean = float(np.nanmean(rise)) if rise.size > 0 else np.nan
    fall_mean = float(np.nanmean(fall)) if fall.size > 0 else np.nan
    if np.isfinite(rise_mean) and np.isfinite(fall_mean) and (rise_mean + fall_mean) > 0:
        slope_asym = float((rise_mean - fall_mean) / ((rise_mean + fall_mean) / 2.0) * 100.0)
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
) -> Dict[str, Any]:
    """
    Rolling-window spectrum descriptors.

    2.2.0: the window is at least rolling_min_periods vibrato periods long
    (default 6; option "_fundamental_hz" or the dominant frequency of the
    whole excerpt gives the period), because a Hann window shorter than four
    periods cannot separate the second harmonic from the fundamental.  Windows
    that reach into the edge guard (edge_guard_s) are not computed.
    """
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

    guard = _finite_or_nan(opts.get("edge_guard_s", 0.5))
    guard = guard if np.isfinite(guard) and guard > 0 else 0.0
    t0 = float(np.nanmin(valid_t)) + guard
    t1 = float(np.nanmax(valid_t)) - guard
    if t1 <= t0:
        return _empty_rolling_result()

    window_s = float(opts.get("rolling_window_s", 0.80))
    step_s = float(opts.get("rolling_step_s", 0.10))
    min_valid_fraction = float(opts.get("rolling_min_valid_fraction", 0.60))
    if window_s <= 0 or step_s <= 0:
        return _empty_rolling_result()

    f0 = _finite_or_nan(opts.get("_fundamental_hz", np.nan))
    if not np.isfinite(f0):
        f0 = _finite_or_nan(compute_modulation_spectrum(times, x, options=opts)["dominant_mod_freq_hz"])
    min_periods = _finite_or_nan(opts.get("rolling_min_periods", 6.0))
    if np.isfinite(f0) and f0 > 0 and np.isfinite(min_periods) and min_periods > 0:
        window_s = max(window_s, min_periods / f0)
    window_periods = float(window_s * f0) if np.isfinite(f0) else np.nan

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
        mask = (times >= start - 1e-9) & (times <= end + 1e-9)
        if np.sum(mask) >= 8:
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

    out = _empty_rolling_result()
    if not centers or not np.any(np.isfinite(dom_freqs)):
        return out
    out.update({
        "rolling_centers_s": np.asarray(centers, dtype=float),
        "rolling_dominant_freq_hz": np.asarray(dom_freqs, dtype=float),
        "rolling_dominant_power_fraction": np.asarray(dom_fracs, dtype=float),
        "rolling_dominant_band_power_fraction": np.asarray(dom_band_fracs, dtype=float),
        "rolling_purity_ratio": np.asarray(purity_ratios, dtype=float),
        "rolling_spectral_entropy": np.asarray(entropies, dtype=float),
        "rolling_window_s_used": float(window_s),
        "rolling_window_periods": window_periods,
    })
    return out


def _empty_rolling_result() -> Dict[str, Any]:
    return {
        "rolling_centers_s": np.array([], dtype=float),
        "rolling_dominant_freq_hz": np.array([], dtype=float),
        "rolling_dominant_power_fraction": np.array([], dtype=float),
        "rolling_dominant_band_power_fraction": np.array([], dtype=float),
        "rolling_purity_ratio": np.array([], dtype=float),
        "rolling_spectral_entropy": np.array([], dtype=float),
        "rolling_window_s_used": np.nan,
        "rolling_window_periods": np.nan,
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
    harmonic_distortion_thd: float = np.nan,
    harmonic_distortion_noise_floor: float = np.nan,
    fundamental_amplitude_cents: float = np.nan,
) -> Tuple[str, str, List[str]]:
    """
    Shape label and reliability (2.2.0 rules).

    The label is decided by (1) how well the cycles repeat (leave-one-out
    waveform similarity) and (2) the harmonic distortion of the mean cycle
    compared with its own noise floor.  The spectrum descriptors (dominant
    fraction, purity, entropy, second component) are no longer used: they
    respond to rate variation and to F0 noise as well as to cycle shape, so
    a sinusoidal vibrato with rate jitter or tracker noise was labelled
    non-sinusoidal or multicomponent.  Their arguments are kept for
    compatibility.  The label "multicomponent_organized" is no longer issued.

    Reliability: "low" with fewer than min_cycles_for_shape cycles, with a
    fundamental below min_shape_half_range_cents, or when no periodic vibrato
    shape is present (similarity < moderate_waveform_similarity, or
    similarity < high_waveform_similarity together with a dominant band power
    fraction < min_dominant_band_fraction_for_shape); "moderate" with fewer
    than 5 cycles or similarity below high_waveform_similarity; otherwise
    "good".  The dominant band fraction is used only as this presence test.
    """
    opts = dict(MODULATION_SHAPE_DEFAULTS)
    if options:
        opts.update(options)

    notes: List[str] = []
    min_cycles = int(opts.get("min_cycles_for_shape", 3))
    sim = _finite_or_nan(waveform_similarity_mean)
    sine_corr = _finite_or_nan(sine_template_correlation)
    sine_nrmse = _finite_or_nan(sine_template_nrmse)
    thd = _finite_or_nan(harmonic_distortion_thd)
    thd_floor = _finite_or_nan(harmonic_distortion_noise_floor)
    amplitude = _finite_or_nan(fundamental_amplitude_cents)
    if not np.isfinite(amplitude):
        amplitude = _finite_or_nan(modulation_half_range_cents)

    min_amplitude = float(opts.get("min_shape_half_range_cents", 8.0))
    high_sim = float(opts["high_waveform_similarity"])
    mod_sim = float(opts["moderate_waveform_similarity"])
    max_thd = float(opts.get("max_sinusoidal_thd", 0.05))
    high_sine_corr = float(opts.get("high_sine_template_correlation", 0.995))
    max_sine_nrmse = float(opts.get("max_sine_template_nrmse", 0.030))

    if n_shape_cycles < min_cycles or not np.isfinite(sim):
        return (
            "insufficient_data",
            "low",
            ["Too few complete cycles away from the excerpt edges for cycle-shape analysis."],
        )

    if np.isfinite(amplitude) and amplitude < min_amplitude:
        return (
            "weak_modulation",
            "low",
            ["The modulation at the vibrato rate is below the recommended amplitude for shape classification."],
        )

    dom_band = _finite_or_nan(dominant_band_power_fraction)
    min_band = float(opts.get("min_dominant_band_fraction_for_shape", 0.35))
    no_dominant = np.isfinite(dom_band) and dom_band < min_band
    if sim < mod_sim or (sim < high_sim and no_dominant):
        return (
            "complex_or_irregular",
            "low",
            ["Successive cycles do not repeat a common shape (no periodic vibrato shape, or a very noisy contour); shape descriptors of the mean cycle are not reported."],
        )

    reliability = "good" if (n_shape_cycles >= 5 and sim >= high_sim) else "moderate"

    if sim < high_sim:
        label = "moderately_organized"
        notes.append("A common cycle shape exists but successive cycles differ (noise or irregular vibrato); the shape descriptors refer to the mean cycle.")
    elif np.isfinite(thd):
        floor = thd_floor if np.isfinite(thd_floor) else 0.0
        if thd >= max_thd and thd >= 2.0 * floor:
            label = "regular_non_sinusoidal"
            notes.append("Cycle shape repeats consistently and its harmonic distortion exceeds the noise floor.")
        elif thd < max_thd:
            label = "sinusoidal_like"
            notes.append("Cycle shape repeats consistently and the mean cycle is close to a sine wave.")
        else:
            label = "mixed_shape"
            notes.append("Cycle shape repeats, but the harmonic distortion is not distinguishable from its noise floor.")
    elif np.isfinite(sine_corr) and np.isfinite(sine_nrmse):
        if sine_corr >= high_sine_corr and sine_nrmse <= max_sine_nrmse:
            label = "sinusoidal_like"
            notes.append("The repeated cycle is close to a sine wave.")
        else:
            label = "regular_non_sinusoidal"
            notes.append("Cycle shape repeats consistently, but the repeated modulation is not a pure sinusoid.")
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

    2.2.0: when the de-drifted (not band-passed) contour is supplied as
    shape_component_cents it is used for the spectrum, the rolling track and
    the cycle shape, because the vibrato-band component has lost the
    harmonics of the vibrato rate.  The band-passed component is used only if
    no shape component is given or with spectrum_source="vibrato_band".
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

    use_band_passed = str(opts.get("spectrum_source", "shape")).strip().lower() == "vibrato_band"
    spec_signal = vib if use_band_passed else shape_vib
    spectrum = compute_modulation_spectrum(times, spec_signal, options=opts)

    inner = dict(opts)
    inner["_fundamental_hz"] = spectrum["dominant_mod_freq_hz"]
    cycles = compute_cycle_waveform_similarity(times, shape_vib, phase_rad=phase_rad, options=inner)

    # Half-range of the contour over the complete cycles used for the shape.
    half_range = np.nan
    span = cycles.get("complete_cycle_span_s")
    if span is not None:
        in_span = np.isfinite(times) & (times >= span[0]) & (times < span[1]) & np.isfinite(shape_vib)
        if np.sum(in_span) >= 10:
            seg = shape_vib[in_span]
            half_range = 0.5 * (float(np.percentile(seg, 95)) - float(np.percentile(seg, 5)))

    sim_mean = _finite_or_nan(cycles["waveform_similarity_mean"])
    min_sim = float(opts.get("min_similarity_for_shape", opts["moderate_waveform_similarity"]))
    repeatable = np.isfinite(sim_mean) and sim_mean >= min_sim
    dom_band = _finite_or_nan(spectrum.get("dominant_band_power_fraction", np.nan))
    if (
        repeatable
        and sim_mean < float(opts["high_waveform_similarity"])
        and np.isfinite(dom_band)
        and dom_band < float(opts.get("min_dominant_band_fraction_for_shape", 0.35))
    ):
        repeatable = False
    if repeatable:
        sine_fit = compute_sine_template_fit(cycles.get("waveform_template", np.array([], dtype=float)))
        model = {k: cycles[k] for k in _empty_harmonic_model()}
    else:
        # No repeated cycle: an average of phase-aligned noise looks like a
        # sinusoid, so shape values of the mean cycle would be misleading.
        sine_fit = compute_sine_template_fit(np.array([], dtype=float))
        model = _empty_harmonic_model()
        model["fundamental_amplitude_cents"] = cycles["fundamental_amplitude_cents"]
        model["harmonics_used"] = cycles["harmonics_used"]

    if bool(opts.get("compute_rolling_shape", True)):
        rolling = compute_rolling_modulation_shape(times, spec_signal, options=inner)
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
        modulation_half_range_cents=half_range,
        second_to_dominant_power_ratio=spectrum["second_to_dominant_power_ratio"],
        harmonic_distortion_thd=model["harmonic_distortion_thd"],
        harmonic_distortion_noise_floor=model["harmonic_distortion_noise_floor"],
        fundamental_amplitude_cents=cycles["fundamental_amplitude_cents"],
        options=opts,
    )

    if cycles["n_shape_cycles"] < int(opts.get("min_cycles_for_shape", 3)):
        guard = _finite_or_nan(cycles.get("edge_guard_s", np.nan))
        if np.isfinite(guard) and guard > 0:
            notes.append(
                f"Cycles within {guard:.2f} s of the excerpt edges are excluded (reference-line transient); "
                "a longer excerpt is needed for cycle-shape values."
            )
    if np.isfinite(_finite_or_nan(spectrum["dominant_mod_freq_hz"])) and not np.isfinite(_finite_or_nan(spectrum["second_mod_freq_hz"])):
        if np.isfinite(_finite_or_nan(spectrum["second_to_dominant_power_ratio"])):
            notes.append("No second spectral component above the window leakage level; the second-to-dominant ratio is reported as 0.")
        else:
            notes.append("Excerpt too short to search for a second spectral component outside the main lobe of the dominant one.")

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
        analysis_band_high_hz=spectrum["analysis_band_high_hz"],
        mainlobe_halfwidth_hz=spectrum["mainlobe_halfwidth_hz"],

        n_shape_cycles=cycles["n_shape_cycles"],
        waveform_similarity_mean=cycles["waveform_similarity_mean"],
        waveform_similarity_sd=cycles["waveform_similarity_sd"],
        waveform_similarity_index=cycles["waveform_similarity_index"],
        sine_template_correlation=sine_fit["sine_template_correlation"],
        sine_template_r2=sine_fit["sine_template_r2"],
        sine_template_nrmse=sine_fit["sine_template_nrmse"],
        waveform_template=cycles["waveform_template"],
        cycle_waveforms=cycles["cycle_waveforms"],
        model_cycle_cents=model["model_cycle_cents"],
        edge_guard_s=_finite_or_nan(cycles.get("edge_guard_s", np.nan)),

        fundamental_amplitude_cents=model["fundamental_amplitude_cents"],
        harmonics_used=int(model["harmonics_used"]),
        harmonic2_amplitude_ratio=model["harmonic2_amplitude_ratio"],
        harmonic2_phase_rad=model["harmonic2_phase_rad"],
        harmonic3_amplitude_ratio=model["harmonic3_amplitude_ratio"],
        harmonic_distortion_thd=model["harmonic_distortion_thd"],
        harmonic_distortion_noise_floor=model["harmonic_distortion_noise_floor"],
        rise_fraction=model["rise_fraction"],

        positive_excursion_mean_cents=model["positive_excursion_mean_cents"],
        negative_excursion_mean_cents=model["negative_excursion_mean_cents"],
        pos_neg_balance_ratio=model["pos_neg_balance_ratio"],
        pos_neg_asymmetry_percent=model["pos_neg_asymmetry_percent"],
        crest_trough_asymmetry_percent=model["crest_trough_asymmetry_percent"],
        slope_rise_fall_asymmetry_percent=model["slope_rise_fall_asymmetry_percent"],
        modulation_half_range_cents=half_range,

        rolling_centers_s=rolling["rolling_centers_s"],
        rolling_dominant_freq_hz=rolling["rolling_dominant_freq_hz"],
        rolling_dominant_power_fraction=rolling["rolling_dominant_power_fraction"],
        rolling_dominant_band_power_fraction=rolling.get("rolling_dominant_band_power_fraction", np.array([], dtype=float)),
        rolling_purity_ratio=rolling["rolling_purity_ratio"],
        rolling_spectral_entropy=rolling["rolling_spectral_entropy"],
        rolling_window_s_used=_finite_or_nan(rolling.get("rolling_window_s_used", np.nan)),
        rolling_window_periods=_finite_or_nan(rolling.get("rolling_window_periods", np.nan)),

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

    filename is accepted only for GUI compatibility. It is not used internally.
    """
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

    Returns BOTH the legacy lowercase keys and the GUI/batch ModShape_* keys.

    2.2.0 changes in meaning (names unchanged)
    ------------------------------------------
    * *_asymmetry_percent values are signed (see _cycle_harmonic_model).
    * dominant_power_fraction equals dominant_band_power_fraction.
    * waveform_similarity_index is 100 x max(mean leave-one-out r, 0).
    * second_* are NaN when no component exists above the leakage level; the
      ratio is then 0 and the purity 1 (NaN if the excerpt is too short).
    New keys: harmonic ratios, harmonic distortion and its noise floor,
    fundamental amplitude, rise fraction, analysis band, main-lobe half-width,
    edge guard and rolling window.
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
        "analysis_band_high_hz": _scalar(result.analysis_band_high_hz),
        "mainlobe_halfwidth_hz": _scalar(result.mainlobe_halfwidth_hz),

        "n_shape_cycles": int(result.n_shape_cycles) if result.n_shape_cycles is not None else 0,
        "edge_guard_s": _scalar(result.edge_guard_s),
        "waveform_similarity_mean": _scalar(result.waveform_similarity_mean),
        "waveform_similarity_sd": _scalar(result.waveform_similarity_sd),
        "waveform_similarity_index": _scalar(result.waveform_similarity_index),

        "sine_template_correlation": _scalar(result.sine_template_correlation),
        "sine_template_r2": _scalar(result.sine_template_r2),
        "sine_template_nrmse": _scalar(result.sine_template_nrmse),

        "fundamental_amplitude_cents": _scalar(result.fundamental_amplitude_cents),
        "harmonics_used": int(result.harmonics_used),
        "harmonic2_amplitude_ratio": _scalar(result.harmonic2_amplitude_ratio),
        "harmonic2_phase_rad": _scalar(result.harmonic2_phase_rad),
        "harmonic3_amplitude_ratio": _scalar(result.harmonic3_amplitude_ratio),
        "harmonic_distortion_thd": _scalar(result.harmonic_distortion_thd),
        "harmonic_distortion_noise_floor": _scalar(result.harmonic_distortion_noise_floor),
        "rise_fraction": _scalar(result.rise_fraction),

        "positive_excursion_mean_cents": _scalar(result.positive_excursion_mean_cents),
        "negative_excursion_mean_cents": _scalar(result.negative_excursion_mean_cents),
        "pos_neg_balance_ratio": _scalar(result.pos_neg_balance_ratio),
        "pos_neg_asymmetry_percent": _scalar(result.pos_neg_asymmetry_percent),
        "crest_trough_asymmetry_percent": _scalar(result.crest_trough_asymmetry_percent),
        "slope_rise_fall_asymmetry_percent": _scalar(result.slope_rise_fall_asymmetry_percent),
        "modulation_half_range_cents": _scalar(result.modulation_half_range_cents),

        "rolling_window_s_used": _scalar(result.rolling_window_s_used),
        "rolling_window_periods": _scalar(result.rolling_window_periods),

        "top_component_freqs_hz": _join_array(result.top_component_freqs_hz),
        "top_component_power_fractions": _join_array(result.top_component_power_fractions),

        "shape_notes": notes_text,
    }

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
        # Name used by the GUI "not run" row.
        "ModShape_DominantBinPowerFraction": legacy["dominant_power_fraction"],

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
        "ModShape_AnalysisBandHigh_Hz": legacy["analysis_band_high_hz"],
        "ModShape_MainLobeHalfWidth_Hz": legacy["mainlobe_halfwidth_hz"],

        # Cycle waveform consistency
        "ModShape_ShapeCyclesUsed": legacy["n_shape_cycles"],
        "ModShape_CyclesUsed": legacy["n_shape_cycles"],
        "ModShape_EdgeGuard_s": legacy["edge_guard_s"],
        "ModShape_WaveformSimilarityMean": legacy["waveform_similarity_mean"],
        # Name used by the GUI "not run" row.
        "ModShape_WaveformSimilarity": legacy["waveform_similarity_mean"],
        "ModShape_WaveformSimilaritySD": legacy["waveform_similarity_sd"],
        "ModShape_WaveformSimilarityIndex": legacy["waveform_similarity_index"],

        # Sine-template fit
        "ModShape_SineTemplateCorrelation": legacy["sine_template_correlation"],
        "ModShape_SineFitR": legacy["sine_template_correlation"],
        "ModShape_SineTemplateR2": legacy["sine_template_r2"],
        "ModShape_SineTemplateNRMSE": legacy["sine_template_nrmse"],

        # Harmonic model of the mean cycle (2.2.0)
        "ModShape_FundamentalAmplitude_cents": legacy["fundamental_amplitude_cents"],
        "ModShape_HarmonicsUsed": legacy["harmonics_used"],
        "ModShape_Harmonic2AmplitudeRatio": legacy["harmonic2_amplitude_ratio"],
        "ModShape_Harmonic2Phase_rad": legacy["harmonic2_phase_rad"],
        "ModShape_Harmonic3AmplitudeRatio": legacy["harmonic3_amplitude_ratio"],
        "ModShape_HarmonicDistortionTHD": legacy["harmonic_distortion_thd"],
        "ModShape_HarmonicDistortionNoiseFloor": legacy["harmonic_distortion_noise_floor"],
        "ModShape_RiseFraction": legacy["rise_fraction"],

        # Asymmetry (signed since 2.2.0)
        "ModShape_PositiveExcursionMean_cents": legacy["positive_excursion_mean_cents"],
        "ModShape_NegativeExcursionMean_cents": legacy["negative_excursion_mean_cents"],
        "ModShape_PosNegBalanceRatio": legacy["pos_neg_balance_ratio"],

        "ModShape_PosNegAsymmetry_%": legacy["pos_neg_asymmetry_percent"],
        "ModShape_PosNegAsymmetryPercent": legacy["pos_neg_asymmetry_percent"],
        # Name used by the GUI "not run" row.
        "ModShape_PositiveNegativeAsymmetry_%": legacy["pos_neg_asymmetry_percent"],

        "ModShape_CrestTroughAsymmetry_%": legacy["crest_trough_asymmetry_percent"],
        "ModShape_CrestTroughAsymmetryPercent": legacy["crest_trough_asymmetry_percent"],

        "ModShape_RiseFallSlopeAsymmetry_%": legacy["slope_rise_fall_asymmetry_percent"],
        "ModShape_RiseFallSlopeAsymmetryPercent": legacy["slope_rise_fall_asymmetry_percent"],

        "ModShape_HalfRange_cents": legacy["modulation_half_range_cents"],
        "ModShape_ModulationHalfRange_cents": legacy["modulation_half_range_cents"],

        "ModShape_RollingWindow_s": legacy["rolling_window_s_used"],
        "ModShape_RollingWindowPeriods": legacy["rolling_window_periods"],

        # Top spectral components
        "ModShape_TopComponentFreqs_Hz": legacy["top_component_freqs_hz"],
        "ModShape_TopComponentPowerFractions": legacy["top_component_power_fractions"],

        # Notes
        "ModShape_Notes": legacy["shape_notes"],
    }

    out = {}
    out.update(legacy)
    out.update(modshape)
    return out


def modulation_shape_empty_dict(
    shape_label: str = "not_run",
    reliability_label: str = "not_available",
    notes: str = "Modulation shape analysis was not run.",
) -> Dict[str, Any]:
    """
    Dictionary with exactly the keys of modulation_shape_result_to_dict and
    no values (NaN, 0 cycles), for files on which the analysis was not run
    or failed.  Using it keeps the CSV columns identical in every row.
    """
    empty = ModulationShapeResult(
        duration_s=np.nan,
        reliability_label=str(reliability_label),
        shape_label=str(shape_label),
        notes=[str(notes)] if notes else [],
    )
    return modulation_shape_result_to_dict(empty)


def modulation_shape_spectrum_to_dataframe(result: ModulationShapeResult) -> pd.DataFrame:
    """
    Spectrum table.  power_fraction is the fraction of the band power in one
    FFT bin (it scales with the zero-padding factor and is meaningful only as
    a relative curve); power_db_re_peak does not depend on it.
    """
    n = min(result.spectrum_freq_hz.size, result.spectrum_power.size, result.spectrum_power_norm.size)
    if n == 0:
        return pd.DataFrame(columns=["frequency_hz", "power", "power_fraction", "power_db_re_peak"])
    power = np.asarray(result.spectrum_power[:n], dtype=float)
    peak = float(np.nanmax(power)) if np.any(np.isfinite(power)) else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(power / peak) if np.isfinite(peak) and peak > 0 else np.full(n, np.nan)
    return pd.DataFrame({
        "frequency_hz": result.spectrum_freq_hz[:n],
        "power": power,
        "power_fraction": result.spectrum_power_norm[:n],
        "power_db_re_peak": db,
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


def _cycle_phase_axis(n_points: int) -> np.ndarray:
    """Phase (in cycles) of the cycle samples: j / n_points, 1.0 excluded."""
    return np.arange(int(n_points), dtype=float) / float(max(int(n_points), 1))


def modulation_shape_waveforms_to_dataframe(result: ModulationShapeResult) -> pd.DataFrame:
    if result.cycle_waveforms.size == 0:
        return pd.DataFrame()

    n_cycles, n_points = result.cycle_waveforms.shape
    phase = _cycle_phase_axis(n_points)
    return pd.DataFrame({
        "cycle_index": np.repeat(np.arange(1, n_cycles + 1), n_points),
        "normalized_phase": np.tile(phase, n_cycles),
        "vibrato_component_cents": np.asarray(result.cycle_waveforms, dtype=float).ravel(),
    })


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


def _add_card(fig, ax, pad_x=0.012, pad_y=0.026, pad_bottom=None, pad_left=None) -> None:
    pos = ax.get_position()
    pad_bottom = pad_y if pad_bottom is None else pad_bottom
    pad_left = pad_x if pad_left is None else pad_left
    x0 = max(0.0, pos.x0 - pad_left)
    y0 = max(0.0, pos.y0 - pad_bottom)
    card = FancyBboxPatch(
        (x0, y0),
        min(1.0 - x0, pos.x1 + pad_x - x0),
        min(1.0 - y0, pos.y1 + pad_y - y0),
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


def _style_legend(leg) -> None:
    if leg:
        leg.get_frame().set_facecolor("#0d1d31")
        leg.get_frame().set_edgecolor("#3a638d")
        for txt in leg.get_texts():
            txt.set_color("#edf4ff")


def plot_modulation_shape_panel(
    result: ModulationShapeResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> Optional[str]:
    """Create a report-style PNG for the modulation-shape analysis."""
    import os
    import textwrap

    fig = plt.figure(figsize=(15.5, 10.5), facecolor="#07111f")
    gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.965, top=0.845, bottom=0.085, wspace=0.26, hspace=0.46)

    fig.text(0.5, 0.972, "Vibrato Modulation Shape Analysis", ha="center", va="top",
             fontsize=21, fontweight="bold", color="#edf4ff")
    if filename:
        name = os.path.basename(str(filename)) or str(filename)
        if len(name) > 110:
            name = name[:53] + " ... " + name[-52:]
        fig.text(0.5, 0.928, name, ha="center", va="top", fontsize=10.5, color="#9fb5d6")
    fig.text(0.035, 0.972, "∿  VibratoScope", ha="left", va="top", fontsize=12.5, fontweight="bold", color="#dbeafe")

    f_dom = _finite_or_nan(result.dominant_mod_freq_hz)

    # A. Modulation spectrum (dB re. the dominant peak)
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "Modulation spectrum", "Modulation frequency (Hz)", "Power (dB re. dominant peak)")
    if result.spectrum_freq_hz.size > 0 and np.any(result.spectrum_power > 0):
        peak = float(np.nanmax(result.spectrum_power))
        with np.errstate(divide="ignore", invalid="ignore"):
            level_db = 10.0 * np.log10(np.maximum(result.spectrum_power, 1e-300) / peak)
        ax1.plot(result.spectrum_freq_hz, level_db, color="#38d8ff", linewidth=1.8)
        ax1.set_ylim(-60.0, 4.0)
        f_hi = float(result.spectrum_freq_hz[-1])
        if np.isfinite(f_dom):
            ax1.axvline(f_dom, color="#35d64f", linestyle="--", linewidth=1.4, label=f"Dominant {f_dom:.2f} Hz")
            first = True
            for k in (2, 3, 4):
                if k * f_dom <= f_hi:
                    ax1.axvline(k * f_dom, color="#9fb5d6", linestyle=":", linewidth=1.0,
                                label="Harmonics of the dominant (2x, 3x, ...)" if first else None)
                    first = False
        if np.isfinite(result.second_mod_freq_hz):
            ax1.axvline(result.second_mod_freq_hz, color="#ff4d45", linestyle="--", linewidth=1.2,
                        label=f"Second component {result.second_mod_freq_hz:.2f} Hz")
        _style_legend(ax1.legend(loc="upper right", fontsize=8))
    else:
        ax1.text(0.5, 0.5, "Spectrum not available", ha="center", va="center", transform=ax1.transAxes, color="#9fb5d6")

    # B. Rolling spectrum descriptors
    ax2 = fig.add_subplot(gs[0, 1])
    win_s = _finite_or_nan(result.rolling_window_s_used)
    win_p = _finite_or_nan(result.rolling_window_periods)
    if np.isfinite(win_s) and np.isfinite(win_p):
        roll_title = f"Rolling spectrum descriptors (window {win_s:.2f} s = {win_p:.1f} vibrato periods)"
    else:
        roll_title = "Rolling spectrum descriptors"
    _style_ax(ax2, roll_title, "Time at window centre (s)", "Dimensionless, 0 to 1")
    if result.rolling_centers_s.size > 0:
        marker = "o" if result.rolling_centers_s.size < 4 else None
        ax2.plot(result.rolling_centers_s, result.rolling_dominant_band_power_fraction, color="#35d64f",
                 linewidth=2.0, marker=marker, label="Dominant band power fraction")
        ax2.plot(result.rolling_centers_s, result.rolling_purity_ratio, color="#38d8ff", linewidth=2.0,
                 linestyle="--", marker=marker, label="Purity: dominant / (dominant + second)")
        ax2.plot(result.rolling_centers_s, result.rolling_spectral_entropy, color="#ffb703", linewidth=2.0,
                 marker=marker, label="Spectral entropy (0 = one component)")
        ax2.set_ylim(-0.05, 1.05)
        if np.isfinite(result.duration_s) and result.duration_s > 0:
            ax2.set_xlim(float(result.rolling_centers_s[0]) - 0.5 * max(win_s, 0.0) if np.isfinite(win_s) else None,
                         float(result.rolling_centers_s[-1]) + 0.5 * max(win_s, 0.0) if np.isfinite(win_s) else None)
        _style_legend(ax2.legend(loc="center right", fontsize=8))
    else:
        ax2.text(0.5, 0.5, "Rolling analysis not available\n(excerpt shorter than the window plus edge guards)",
                 ha="center", va="center", transform=ax2.transAxes, color="#9fb5d6")
        ax2.set_xticks([])
        ax2.set_yticks([])

    # C. Cycle waveform overlay
    ax3 = fig.add_subplot(gs[1, 0])
    n_total = int(result.cycle_waveforms.shape[0]) if result.cycle_waveforms.size > 0 else 0
    n_show = min(20, n_total)
    cyc_title = "Cycle waveform consistency"
    if n_total:
        cyc_title += f" ({n_show} of {n_total} cycles drawn)" if n_show < n_total else f" ({n_total} cycles)"
    _style_ax(ax3, cyc_title, "Cycle phase (fraction of period; 0 = crest of the fundamental)",
              "De-drifted F0 (cents re. cycle mean)")
    if n_total:
        n_points = result.cycle_waveforms.shape[1]
        phase = _cycle_phase_axis(n_points)
        centred = result.cycle_waveforms - np.mean(result.cycle_waveforms, axis=1, keepdims=True)
        for i in range(n_show):
            ax3.plot(phase, centred[i], color="#7dd3fc", alpha=0.55, linewidth=0.9,
                     label="Individual cycles" if i == 0 else None)
        if result.model_cycle_cents.size == n_points:
            ax3.plot(phase, result.model_cycle_cents, color="#ffffff", linewidth=2.4,
                     label=f"Mean cycle (harmonics 1-{int(result.harmonics_used)})")
        else:
            ax3.plot(phase, np.nanmedian(centred, axis=0), color="#ffffff", linewidth=2.4, label="Median cycle")
        a1 = _finite_or_nan(result.fundamental_amplitude_cents)
        if np.isfinite(a1) and result.model_cycle_cents.size == n_points:
            ax3.plot(phase, a1 * np.cos(2.0 * np.pi * phase), color="#ffb703", linewidth=1.4, linestyle="--",
                     label="Fundamental only (sinusoid)")
        ax3.set_xlim(0.0, 1.0)
        y_lo, y_hi = ax3.get_ylim()
        ax3.set_ylim(y_lo, y_hi + 0.16 * (y_hi - y_lo))   # room for the legend
        _style_legend(ax3.legend(loc="upper center", fontsize=8, ncol=3))
    else:
        ax3.text(0.5, 0.5, "Cycle waveforms not available\n(too few complete cycles away from the excerpt edges)",
                 ha="center", va="center", transform=ax3.transAxes, color="#9fb5d6")
        ax3.set_yticks([])

    # D. Summary text
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#0a1728")
    ax4.axis("off")

    def _signed(value: Any, fmt: str = "+.1f") -> str:
        return _fmt(value, fmt)

    if np.isfinite(_finite_or_nan(result.second_mod_freq_hz)):
        second_line = (f"Second component: {_fmt(result.second_mod_freq_hz, '.2f')} Hz, "
                       f"power ratio {_fmt(result.second_to_dominant_power_ratio, '.3f')}")
    elif np.isfinite(_finite_or_nan(result.second_to_dominant_power_ratio)):
        second_line = "Second component: none above the window leakage level"
    else:
        second_line = "Second component: not searchable (excerpt too short)"

    lines = [
        ("h", f"Shape label: {result.shape_label}"),
        ("t", f"Reliability: {result.reliability_label}"),
        ("s", ""),
        ("t", f"Dominant modulation frequency: {_fmt(result.dominant_mod_freq_hz, '.2f')} Hz"),
        ("t", f"Dominant band power fraction: {_fmt(result.dominant_band_power_fraction, '.3f')}"),
        ("t", second_line),
        ("t", f"Spectral entropy: {_fmt(result.modulation_spectral_entropy, '.3f')}   "
              f"bandwidth: {_fmt(result.modulation_spectral_bandwidth_hz, '.2f')} Hz"),
        ("s", ""),
        ("t", f"Cycles used: {result.n_shape_cycles}   leave-one-out similarity r = {_fmt(result.waveform_similarity_mean, '.3f')}"),
        ("t", f"Fundamental amplitude: {_fmt(result.fundamental_amplitude_cents, '.1f')} cents   "
              f"half-range (5-95 %): {_fmt(result.modulation_half_range_cents, '.1f')} cents"),
        ("t", f"Harmonics (amplitude re. fundamental): H2 {_fmt(result.harmonic2_amplitude_ratio, '.3f')}, "
              f"H3 {_fmt(result.harmonic3_amplitude_ratio, '.3f')}"),
        ("t", f"Harmonic distortion: {_fmt(result.harmonic_distortion_thd, '.3f')} "
              f"(noise floor {_fmt(result.harmonic_distortion_noise_floor, '.3f')})"),
        ("t", f"Sine-template fit: r = {_fmt(result.sine_template_correlation, '.3f')}, NRMSE = {_fmt(result.sine_template_nrmse, '.3f')}"),
        ("s", ""),
        ("t", f"Crest/trough asymmetry: {_signed(result.crest_trough_asymmetry_percent)} %  (+ = larger upward excursion)"),
        ("t", f"Above/below-mean asymmetry: {_signed(result.pos_neg_asymmetry_percent)} %  (+ = higher, shorter upper part)"),
        ("t", f"Rise fraction (10-90 % rise / rise + fall): {_fmt(result.rise_fraction, '.3f')}  (0.5 = symmetric)"),
        ("t", f"Rise/fall slope asymmetry: {_signed(result.slope_rise_fall_asymmetry_percent)} %  (+ = faster rise)"),
        ("s", ""),
        ("n", str(result.notes[0]) if getattr(result, "notes", None) else ""),
        ("n", "This describes modulation shape and sinusoidal purity, not the entire vibrato regularity construct."),
    ]

    y = 0.975
    for kind, line in lines:
        if kind == "s":
            y -= 0.026
            continue
        if kind == "h":
            ax4.text(0.0, y, line, ha="left", va="top", transform=ax4.transAxes, fontsize=11.5,
                     color="#edf4ff", fontweight="bold")
            y -= 0.058
            continue
        if not line:
            continue
        wrapped = textwrap.wrap(line, width=78) or [""]
        for part in wrapped:
            ax4.text(0.0, y, part, ha="left", va="top", transform=ax4.transAxes,
                     fontsize=9.3, color="#9fb5d6" if kind == "n" else "#edf4ff",
                     style="italic" if kind == "n" else "normal")
            y -= 0.047

    for ax in [ax1, ax2, ax3]:
        _add_card(fig, ax, pad_y=0.034, pad_bottom=0.060, pad_left=0.050)
    _add_card(fig, ax4, pad_y=0.034, pad_bottom=0.060, pad_left=0.050)

    if save_path:
        fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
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
