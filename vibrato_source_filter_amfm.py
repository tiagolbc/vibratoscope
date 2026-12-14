from __future__ import annotations

"""
vibrato_source_filter_amfm.py
=============================

Experimental source-filter AM/FM coupling module for VibratoScope.

This module is designed as an OPTIONAL research layer. It does not replace the
existing amplitude-coupling calculation in vibrato_dynamics.py.

Scientific idea
---------------
Observed amplitude modulation during vocal vibrato may arise from different
mechanisms:

1. A true source-level amplitude or glottal-flow modulation.
2. A passive source-filter effect: as f0 moves up and down, voice-source
   harmonics move through the vocal-tract spectral envelope, producing harmonic
   amplitude changes even if the singer is not actively modulating loudness.
3. Recording or production factors such as microphone movement, compression,
   room response, source separation artifacts, or accompaniment.

This module estimates three related time series:

    observed_am_db(t)
    predicted_filter_am_db(t)
    residual_am_db(t) = observed_am_db(t) - predicted_filter_am_db(t)

2.2.0 definitions
-----------------
* Harmonic levels are measured by frequency-following demodulation: each
  harmonic is shifted to 0 Hz with the phase of h x F0(t) before windowing,
  so the frequency sweep of the harmonic inside the window no longer lowers
  its level (2.1.x: FM alone gave up to 1.4 dB SD of false AM).
* All SDs, the common-mode / harmonic-specific split and the label are
  computed on the band-passed tracks, after trimming the filter edges.
* predicted_filter_am is what a fixed spectral envelope predicts: for each
  harmonic, the level is regressed on the F0 deviation (linear and quadratic
  terms, i.e. local slope and curvature of the envelope along the actual
  frequency excursion of that harmonic). Level differences between
  harmonics are not used, so the spectral tilt of the source does not enter.
  A curvature common to all harmonics, and a common slope steeper than
  18 dB/octave, are not attributed to the envelope. AM that lags F0 is not
  fitted. A small common level change in phase with F0 cannot be told from
  an envelope tilt and stays in the prediction ("compatible with").
* Coupling is evaluated at 1x and 2x the vibrato rate. AM at 2x the rate is
  what a harmonic sitting on a resonance peak produces.
* r and PLV come with p-values that use the number of vibrato cycles.

The predicted term is an approximate harmonic-resonance interaction estimate.
It is not a full inverse-filtering or physiological source model.

Interpretation caution
----------------------
This module should be presented as experimental. It is best used with controlled
sustained vowels and clean isolated voice recordings. It should not be used to
claim active amplitude vibrato from commercial recordings without caution.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import stft, butter, filtfilt, hilbert, resample_poly
except Exception:  # pragma: no cover
    stft = None
    butter = None
    filtfilt = None
    hilbert = None
    resample_poly = None

try:
    from scipy.interpolate import interp1d
except Exception:  # pragma: no cover
    interp1d = None

try:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyBboxPatch
except Exception:  # pragma: no cover
    plt = None
    GridSpec = None
    FancyBboxPatch = None


SOURCE_FILTER_AMFM_DEFAULTS: Dict[str, Any] = {
    "max_harmonic": 12,
    "max_frequency_hz": 5000.0,
    "window_ms": 46.0,
    "step_ms": 5.0,
    "db_floor": -120.0,
    "envelope_smoothing_frames": 9,
    "min_valid_harmonics": 3,
    "bandpass_low_hz": 2.0,
    "bandpass_high_hz": 15.0,
    "bandpass_order": 4,
    "lag_search_s": 0.25,
    # 2.2.0
    "tracking_method": "demodulation",   # "demodulation" | "stft_peak" (2.1.x)
    "window_periods": 6.0,               # window = min(window_ms, window_periods / median F0)
    "f0_time_offset_s": 0.0,             # audio time of F0 time zero (see analyze_source_filter_amfm)
    "raw_edge_exclude_s": 0.05,          # level frames dropped at each end before filtering
    "edge_trim_s": 0.20,                 # removed at each end before SD, r, PLV, lag
    "edge_trim_max_fraction": 0.15,      # never trim more than this share of the excerpt per side
    "max_common_slope_db_per_octave": 18.0,
    "ambiguous_common_share": 0.80,
    "low_am_threshold_db": 0.25,
    "filter_fraction_mostly": 0.60,
    "filter_fraction_mixed": 0.25,
    "coupling_min_variance_fraction": 0.30,
    "min_cycles_low": 3.0,
    "min_cycles_good": 8.0,
    "significance_alpha": 0.05,
}

# Descriptive wording for the machine labels (the label strings are unchanged).
INTERPRETATION_TEXT: Dict[str, str] = {
    "low_am_or_undetermined": "little or no amplitude modulation at vibrato rates",
    "mostly_filter_predicted_am": (
        "mostly level changes that follow F0 instantaneously, harmonic by harmonic "
        "(compatible with harmonics moving through a fixed spectral envelope)"),
    "mixed_filter_and_residual_am": (
        "partly predicted by a fixed spectral envelope, partly not"),
    "mostly_residual_or_unexplained_am": (
        "mostly level changes that a fixed spectral envelope does not predict "
        "(delayed relative to F0, or common to all harmonics and too large for an envelope tilt)"),
    "undetermined": "not enough valid data",
}


@dataclass
class SourceFilterAMFMResult:
    duration_s: float
    reliability_label: str
    interpretation_label: str

    times_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    f0_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    fm_component_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    observed_am_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    predicted_filter_am_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    residual_am_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    # Additional decomposition time series.
    # common_mode_am_db is the amplitude modulation shared across harmonics.
    # harmonic_specific_rms_db summarizes differential harmonic modulation
    # after removing the common mode.
    # harmonic_specific_tracks_db stores the full harmonic-specific matrix.
    common_mode_am_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    harmonic_specific_rms_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    harmonic_specific_tracks_db: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))

    observed_am_component_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    predicted_filter_am_component_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    residual_am_component_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    # Band-passed versions of the decomposition series.
    common_mode_am_component_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    harmonic_specific_rms_component_db: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    harmonic_numbers: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    harmonic_freqs_hz: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    harmonic_amps_db: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    harmonic_predicted_db: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    harmonic_residual_db: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))

    observed_fm_am_r: float = np.nan
    observed_fm_am_lag_s: float = np.nan
    observed_fm_am_plv: float = np.nan
    predicted_fm_am_r: float = np.nan
    predicted_fm_am_lag_s: float = np.nan
    predicted_fm_am_plv: float = np.nan
    residual_fm_am_r: float = np.nan
    residual_fm_am_lag_s: float = np.nan
    residual_fm_am_plv: float = np.nan

    observed_am_sd_db: float = np.nan
    predicted_am_sd_db: float = np.nan
    residual_am_sd_db: float = np.nan
    predicted_fraction_of_observed_variance: float = np.nan

    # Additional experimental decomposition.
    # common_mode_am_sd_db captures amplitude modulation shared by all tracked harmonics.
    # harmonic_specific_am_sd_db captures differential harmonic modulation after removing the common mode.
    # harmonic_specific_fraction estimates how much of the total harmonic modulation is harmonic-specific.
    common_mode_am_sd_db: float = np.nan
    harmonic_specific_am_sd_db: float = np.nan
    harmonic_specific_fraction: float = np.nan
    classification_basis: str = "not_available"

    # ---- 2.2.0 additions (all default to NaN / "not_available") ----
    interpretation_text: str = "not_available"
    # 1 - var(residual)/var(observed) on the harmonic-mean series, clipped to [0, 1].
    # predicted_fraction_of_observed_variance now holds this value.
    # Pooled over harmonics: 1 - sum var(level - predicted) / sum var(level).
    harmonic_level_explained_fraction: float = np.nan
    harmonic_level_rms_sd_db: float = np.nan
    observed_predicted_r: float = np.nan
    fm_rate_hz: float = np.nan
    n_vibrato_cycles: float = np.nan
    analysis_window_ms: float = np.nan
    edge_trim_s: float = np.nan
    f0_time_offset_s: float = 0.0
    observed_fm_am_r_p: float = np.nan
    observed_fm_am_plv_p: float = np.nan
    residual_fm_am_r_p: float = np.nan
    residual_fm_am_plv_p: float = np.nan
    observed_fm_am_phase_lag_deg: float = np.nan      # at 1x, positive = AM after FM, [-180, 180]
    observed_am_1x_amplitude_db: float = np.nan       # amplitude (half peak-to-peak) of the 1x component
    observed_am_2x_amplitude_db: float = np.nan
    observed_am_1x_variance_fraction: float = np.nan
    observed_am_2x_variance_fraction: float = np.nan
    observed_am_2x_phase_deg: float = np.nan
    observed_fm_am_plv_2x: float = np.nan
    observed_fm_am_plv_2x_p: float = np.nan
    observed_am_dominant_rate_hz: float = np.nan
    coupling_order_label: str = "not_available"       # 1x_vibrato_rate | 2x_vibrato_rate | none_detected
    coupling_significant: Optional[bool] = None
    harmonic_dominant_order: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    common_f0_locked_slope_db_per_octave: float = np.nan
    common_f0_locked_slope_excluded: Optional[bool] = None
    keep_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))

    notes: List[str] = field(default_factory=list)


def _as_float_array(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _finite_or_nan(value: Any) -> float:
    try:
        value = float(value)
    except Exception:
        return np.nan
    return value if np.isfinite(value) else np.nan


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


def _safe_std(x: np.ndarray) -> float:
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    return float(np.nanstd(x, ddof=1))


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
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
    sx = np.nanstd(xv)
    sy = np.nanstd(yv)
    if sx <= 1e-12 or sy <= 1e-12:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _safe_sampling_rate(times: np.ndarray) -> float:
    t = _as_float_array(times)
    valid = np.isfinite(t)
    if np.sum(valid) < 3:
        return np.nan
    d = np.diff(t[valid])
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return np.nan
    return float(1.0 / np.nanmedian(d))


def _bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int) -> np.ndarray:
    x = _as_float_array(x)
    if x.size < 5 or butter is None or filtfilt is None:
        return x.copy()
    valid = np.isfinite(x)
    if np.sum(valid) < 5:
        return np.full_like(x, np.nan)
    xf = _nan_interp_1d(x)
    xf = xf - np.nanmean(xf)
    nyq = 0.5 * float(fs)
    low_n = np.clip(float(low) / nyq, 1e-6, 0.99999)
    high_n = np.clip(float(high) / nyq, low_n + 1e-6, 0.99999)
    try:
        b, a = butter(int(order), [low_n, high_n], btype="band")
        padlen = 3 * (max(len(a), len(b)) - 1)
        if xf.size <= padlen:
            y = filtfilt(b, a, xf, method="gust")
        else:
            y = filtfilt(b, a, xf, padlen=padlen)
    except Exception:
        y = xf
    y[~valid] = np.nan
    return np.asarray(y, dtype=float)


def _moving_average_nan(x: np.ndarray, window: int) -> np.ndarray:
    x = _as_float_array(x)
    window = int(max(1, window))
    if window <= 1 or x.size == 0:
        return x.copy()
    if window % 2 == 0:
        window += 1
    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    kernel = np.ones(window, dtype=float)
    num = np.convolve(filled, kernel, mode="same")
    den = np.convolve(valid.astype(float), kernel, mode="same")
    out = np.full_like(x, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _interp_to_times(src_times: np.ndarray, src_values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    src_times = _as_float_array(src_times)
    src_values = _as_float_array(src_values)
    target_times = _as_float_array(target_times)
    valid = np.isfinite(src_times) & np.isfinite(src_values)
    if np.sum(valid) < 2:
        return np.full_like(target_times, np.nan, dtype=float)
    t = src_times[valid]
    v = src_values[valid]
    order = np.argsort(t)
    t = t[order]
    v = v[order]
    keep = np.ones_like(t, dtype=bool)
    keep[1:] = np.diff(t) > 0
    t = t[keep]
    v = v[keep]
    if t.size < 2:
        return np.full_like(target_times, np.nan, dtype=float)
    return np.interp(target_times, t, v, left=np.nan, right=np.nan)


def _f0_time_offset(options: Dict[str, Any]) -> float:
    try:
        off = float(options.get("f0_time_offset_s", 0.0))
    except Exception:
        off = 0.0
    return off if np.isfinite(off) else 0.0


def _compute_stft_magnitude(audio_signal: np.ndarray, sr: float, options: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if stft is None:
        raise RuntimeError("scipy.signal.stft is required for source-filter AM/FM analysis.")

    y = _as_float_array(audio_signal)
    if y.size == 0:
        raise ValueError("audio_signal is empty.")

    sr = float(sr)
    win_ms = float(options.get("window_ms", 46.0))
    step_ms = float(options.get("step_ms", 5.0))
    nperseg = max(64, int(round(sr * win_ms / 1000.0)))
    hop = max(1, int(round(sr * step_ms / 1000.0)))
    noverlap = max(0, nperseg - hop)

    # 2.1.0: zero-padding (4x) for a finer frequency grid; harmonic
    # amplitudes are then read at the interpolated spectral peak.
    nfft = int(options.get("nfft_factor", 4)) * nperseg
    freqs, times, Zxx = stft(
        y,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )
    mag = np.abs(Zxx)
    return freqs.astype(float), times.astype(float), mag.astype(float)


def _track_harmonic_amplitudes_stft(
    audio_signal: np.ndarray,
    sr: float,
    target_times: np.ndarray,
    f0_hz: np.ndarray,
    options: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 2.1.x tracker, kept for comparison: options['tracking_method'] = 'stft_peak'.
    freqs, frame_times, mag = _compute_stft_magnitude(audio_signal, sr, options)
    frame_times = frame_times - _f0_time_offset(options)

    f0_frames = _interp_to_times(target_times, f0_hz, frame_times)
    max_h = int(options.get("max_harmonic", 12))
    max_freq = float(options.get("max_frequency_hz", 5000.0))
    db_floor = float(options.get("db_floor", -120.0))

    harmonics = np.arange(1, max_h + 1, dtype=int)
    amp_db = np.full((frame_times.size, harmonics.size), np.nan, dtype=float)
    harm_freq = np.full_like(amp_db, np.nan)

    # 2.1.0: each harmonic amplitude is the quadratically interpolated
    # log-magnitude peak (Smith and Serra, 1987) within +/-25 % of f0 of the
    # expected harmonic frequency. The 2.0.x linear interpolation of the
    # magnitude at h x f0 varied with the position of the harmonic between
    # bins, so FM alone produced spurious harmonic-specific AM (about
    # 0.4 dB SD for a flat-spectrum tone without any AM).
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    log_mag = 20.0 * np.log10(mag + 1e-12)
    for i, f0 in enumerate(f0_frames):
        if not np.isfinite(f0) or f0 <= 0:
            continue
        spectrum_db = log_mag[:, i]
        half = max(1, int(round(0.25 * f0 / df)))
        for j, h in enumerate(harmonics):
            hf = h * f0
            if hf <= 0 or hf > max_freq or hf > freqs[-1]:
                continue
            k0 = int(round(hf / df))
            lo, hi = max(1, k0 - half), min(freqs.size - 2, k0 + half)
            if hi <= lo:
                continue
            k = lo + int(np.argmax(spectrum_db[lo:hi + 1]))
            a, b, c = spectrum_db[k - 1], spectrum_db[k], spectrum_db[k + 1]
            den = a - 2.0 * b + c
            p = 0.5 * (a - c) / den if den < 0 else 0.0
            p = float(np.clip(p, -0.5, 0.5))
            peak_db = b - 0.25 * (a - c) * p
            if np.isfinite(peak_db):
                amp_db[i, j] = max(db_floor, float(peak_db))
                harm_freq[i, j] = (k + p) * df

    return frame_times, harmonics, harm_freq, amp_db


def _analysis_window_s(f0_hz: np.ndarray, options: Dict[str, Any]) -> float:
    """Window length: min(window_ms, window_periods / median F0).

    A window of a fixed 46 ms holds 10 periods at 220 Hz and 20 at 440 Hz;
    it blurs amplitude changes at 2x the vibrato rate (Hann response 0.85
    at 11 Hz) and gains nothing in harmonic separation. Six periods keep
    the neighbouring harmonics outside the Hann main lobe.
    """
    win_s = float(options.get("window_ms", 46.0)) / 1000.0
    f0 = _as_float_array(f0_hz)
    f0 = f0[np.isfinite(f0) & (f0 > 0)]
    periods = float(options.get("window_periods", 6.0) or 0.0)
    if f0.size and periods > 0:
        win_s = min(win_s, periods / float(np.median(f0)))
    return max(win_s, 1e-3)


def _track_harmonic_amplitudes_demod(
    audio_signal: np.ndarray,
    sr: float,
    target_times: np.ndarray,
    f0_hz: np.ndarray,
    options: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Harmonic levels by frequency-following demodulation (2.2.0).

    For each harmonic h the signal is multiplied by exp(-i h phi(t)), with
    phi(t) = 2 pi * integral of F0, which moves the harmonic to 0 Hz and
    removes its frequency sweep. The product is decimated and analysed with
    a Hann window; the level is the interpolated spectral peak within
    +/-25 % of F0 around 0 Hz (so a small F0 error only shifts the peak).
    Frame times are window centres, returned on the F0 time axis.
    """
    if resample_poly is None:
        raise RuntimeError("scipy.signal.resample_poly is required for source-filter AM/FM analysis.")
    y = _as_float_array(audio_signal)
    if y.size == 0:
        raise ValueError("audio_signal is empty.")
    sr = float(sr)
    offset = _f0_time_offset(options)

    t_f0 = _as_float_array(target_times)
    f0_in = _as_float_array(f0_hz)
    ok = np.isfinite(t_f0) & np.isfinite(f0_in) & (f0_in > 0)
    max_h = int(options.get("max_harmonic", 12))
    harmonics = np.arange(1, max_h + 1, dtype=int)
    empty = np.full((0, harmonics.size), np.nan)
    if np.sum(ok) < 2:
        return np.array([], dtype=float), harmonics, empty, empty.copy()

    order = np.argsort(t_f0[ok])
    tv, fv = t_f0[ok][order], f0_in[ok][order]
    f0_med = float(np.median(fv))
    max_freq = float(options.get("max_frequency_hz", 5000.0))
    db_floor = float(options.get("db_floor", -120.0))

    # F0 at every audio sample (the F0 time of sample n is n / sr - offset).
    t_samples = np.arange(y.size) / sr - offset
    f0_samples = np.interp(t_samples, tv, fv)  # edge values held outside the F0 range
    phase = 2.0 * np.pi * np.cumsum(f0_samples) / sr

    # Decimation: keep +/-4 F0 around the demodulated harmonic.
    dec = int(max(1, np.floor(sr / (8.0 * f0_med))))
    sr_d = sr / dec
    win_s = _analysis_window_s(fv, options)
    nper = int(max(16, round(win_s * sr_d)))
    hop = int(max(1, round(float(options.get("step_ms", 5.0)) / 1000.0 * sr_d)))
    n_dec = int(np.ceil(y.size / dec))
    if n_dec < nper:
        return np.array([], dtype=float), harmonics, empty, empty.copy()
    starts = np.arange(0, n_dec - nper + 1, hop)
    centre_audio_s = (starts + 0.5 * (nper - 1)) / sr_d
    frame_times = centre_audio_s - offset
    f0_frames = _interp_to_times(tv, fv, frame_times)

    df = sr_d / (int(options.get("nfft_factor", 4)) * nper)
    kmax = int(max(2, np.ceil(0.25 * f0_med / df))) + 1
    offs = np.arange(-kmax, kmax + 1) * df
    win = np.hanning(nper + 2)[1:-1]
    nn = (np.arange(nper) - 0.5 * (nper - 1)) / sr_d
    basis = (win[:, None] / np.sum(win)) * np.exp(-2j * np.pi * nn[:, None] * offs[None, :])

    amp_db = np.full((frame_times.size, harmonics.size), np.nan, dtype=float)
    harm_freq = np.full_like(amp_db, np.nan)
    valid_frame = np.isfinite(f0_frames) & (f0_frames > 0)
    f0_hi = float(np.max(fv))
    idx = starts[:, None] + np.arange(nper)[None, :]
    chunk = 512
    for j, h in enumerate(harmonics):
        # A harmonic is tracked only if its whole excursion stays below the
        # frequency limit, so no track has frames missing at the F0 maxima.
        if h * f0_hi > max_freq or h * f0_hi >= 0.5 * sr - 0.25 * f0_med:
            continue
        z = y * np.exp(-1j * h * phase)
        if dec > 1:
            # Kaiser beta 12: about -120 dB stop band, so a strong harmonic 8 F0
            # away cannot alias onto the demodulated one.
            z = resample_poly(z, 1, dec, window=("kaiser", 12.0))
        if z.size < n_dec:
            z = np.concatenate([z, np.zeros(n_dec - z.size, dtype=complex)])
        for c0 in range(0, starts.size, chunk):
            sl = slice(c0, min(c0 + chunk, starts.size))
            spec_db = 20.0 * np.log10(np.abs(z[idx[sl]] @ basis) + 1e-12)
            k = 1 + np.argmax(spec_db[:, 1:-1], axis=1)
            rows = np.arange(spec_db.shape[0])
            a, b, c = spec_db[rows, k - 1], spec_db[rows, k], spec_db[rows, k + 1]
            den = a - 2.0 * b + c
            p = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
            p = np.clip(p, -0.5, 0.5)
            peak = b - 0.25 * (a - c) * p
            fr = h * f0_frames[sl] + (k - kmax + p) * df
            good = valid_frame[sl] & np.isfinite(peak) & (fr > 0)
            amp_db[sl, j] = np.where(good, np.maximum(db_floor, peak), np.nan)
            harm_freq[sl, j] = np.where(good, fr, np.nan)

    return frame_times, harmonics, harm_freq, amp_db


def _track_harmonic_amplitudes(
    audio_signal: np.ndarray,
    sr: float,
    target_times: np.ndarray,
    f0_hz: np.ndarray,
    options: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    method = str(options.get("tracking_method", "demodulation")).strip().lower()
    if method == "stft_peak":
        return _track_harmonic_amplitudes_stft(audio_signal, sr, target_times, f0_hz, options)
    return _track_harmonic_amplitudes_demod(audio_signal, sr, target_times, f0_hz, options)


def _aggregate_harmonic_am(harmonic_amps_db: np.ndarray) -> np.ndarray:
    A = np.asarray(harmonic_amps_db, dtype=float)
    if A.size == 0:
        return np.array([], dtype=float)
    out = np.full(A.shape[0], np.nan, dtype=float)
    ok = np.any(np.isfinite(A), axis=1)
    if np.any(ok):
        out[ok] = np.nanmean(A[ok], axis=1)
    return out


def _center_harmonic_tracks(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float).copy()
    if A.size == 0:
        return A
    for j in range(A.shape[1]):
        valid = np.isfinite(A[:, j])
        if np.any(valid):
            A[:, j] -= np.nanmean(A[valid, j])
    return A


def _row_nanmedian(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.size == 0:
        return np.array([], dtype=float)
    out = np.full(A.shape[0], np.nan, dtype=float)
    ok = np.any(np.isfinite(A), axis=1)
    if np.any(ok):
        out[ok] = np.nanmedian(A[ok], axis=1)
    return out


def _common_and_harmonic_specific_am(harmonic_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Decompose harmonic level tracks into:

    1. common_mode(t): the median over harmonics (level change shared by the
       tracked harmonics).
    2. harmonic_specific(t, h): each track minus the common mode.

    Returns common, specific, SD of the common mode, mean over harmonics of
    the SD of the specific tracks, and specific_sd / (common_sd + specific_sd)
    (a ratio of SDs, not of variances).

    The decomposition is descriptive. A common-mode change can come from the
    source, from the recording, or from an overall slope of the spectral
    envelope; magnitudes alone do not separate these.
    """
    A = np.asarray(harmonic_centered, dtype=float)
    if A.size == 0 or A.ndim != 2:
        return np.array([], dtype=float), np.empty((0, 0), dtype=float), np.nan, np.nan, np.nan

    common = _row_nanmedian(A)
    specific = A - common[:, None]
    common_sd = _safe_std(common)

    specific_sds = []
    for j in range(specific.shape[1]):
        sd_j = _safe_std(specific[:, j])
        if np.isfinite(sd_j):
            specific_sds.append(sd_j)
    specific_sd = float(np.mean(specific_sds)) if specific_sds else np.nan

    if np.isfinite(common_sd) and np.isfinite(specific_sd) and (common_sd + specific_sd) > 1e-12:
        frac = float(specific_sd / (common_sd + specific_sd))
    else:
        frac = np.nan

    return common, specific, common_sd, specific_sd, frac


def _harmonic_specific_rms_series(harmonic_specific_am: np.ndarray) -> np.ndarray:
    """RMS over harmonics of the harmonic-specific tracks, per frame."""
    A = np.asarray(harmonic_specific_am, dtype=float)
    if A.size == 0 or A.ndim != 2:
        return np.array([], dtype=float)
    out = np.full(A.shape[0], np.nan, dtype=float)
    ok = np.any(np.isfinite(A), axis=1)
    if np.any(ok):
        out[ok] = np.sqrt(np.nanmean(A[ok] ** 2, axis=1))
    return out


def _predict_f0_locked_harmonic_am(
    tracks_bp: np.ndarray,
    fm_cents: np.ndarray,
    keep: np.ndarray,
    max_common_slope_db_per_octave: float = 18.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Level change that a fixed spectral envelope predicts (2.2.0).

    A harmonic that moves through a fixed envelope E(f) has the level
    S_h + E(h * F0(t)): an instantaneous function of F0. For each harmonic
    the band-passed level is therefore regressed on the F0 deviation x(t)
    in cents,

        level_h(t) ~ b_h * x(t) + c_h * (x(t)^2 - mean(x^2)),

    where b_h is the slope of the envelope along the actual excursion of
    that harmonic (dB per cent) and c_h its curvature. A harmonic on a
    resonance peak has b_h near 0 and c_h < 0 and shows AM at twice the
    vibrato rate. Only the variation of each harmonic with its own
    frequency is used, never the level difference between harmonics, so the
    spectral tilt of the source does not enter, and every tracked harmonic
    (the highest included) gets a prediction.

    Two parts of the fit cannot come from a vocal-tract envelope and are
    left out of the prediction:
    * a curvature common to all harmonics (median of c_h): all harmonics
      cannot sit on resonance peaks at once;
    * a slope common to all harmonics (median of b_h) steeper than
      max_common_slope_db_per_octave: it would require the whole envelope to
      tilt by that amount, which is a common level change in phase with F0
      (source or recording), not a resonance effect. A smaller common slope
      is kept, because magnitudes cannot tell it from an envelope tilt.

    AM that lags F0, or is unrelated to it, is not fitted at all.

    Returns the prediction (frames x harmonics), per harmonic the order
    (1 or 2) of the larger predicted component, and a dict with the common
    slope (dB/octave) and whether it was excluded.
    """
    S = np.asarray(tracks_bp, dtype=float)
    x = _as_float_array(fm_cents)
    pred = np.full_like(S, np.nan, dtype=float)
    n_h = S.shape[1] if S.ndim == 2 else 0
    order = np.full(n_h, np.nan)
    info = {"common_slope_db_per_octave": np.nan, "common_slope_excluded": np.nan,
            "common_slope_share_of_prediction": np.nan}
    if S.ndim != 2 or S.size == 0 or x.size != S.shape[0]:
        return pred, order, info
    keep = np.asarray(keep, dtype=bool)
    if keep.size != x.size:
        keep = np.ones(x.size, dtype=bool)
    base = keep & np.isfinite(x)
    if np.sum(base) < 20 or np.nanstd(x[base]) <= 1e-9:
        return pred, order, info
    mx2 = float(np.mean(x[base] ** 2))
    X_all = np.column_stack([x, x ** 2 - mx2])
    coefs = np.full((n_h, 2), np.nan)
    for j in range(n_h):
        rows = base & np.isfinite(S[:, j])
        if np.sum(rows) < 20:
            continue
        coefs[j], *_ = np.linalg.lstsq(X_all[rows], S[rows, j], rcond=None)
    fitted = np.isfinite(coefs[:, 0])
    if not np.any(fitted):
        return pred, order, info
    b_common = c_common = 0.0
    if np.sum(fitted) >= 3:
        b_med = float(np.median(coefs[fitted, 0]))
        c_common = float(np.median(coefs[fitted, 1]))
        info["common_slope_db_per_octave"] = 1200.0 * b_med
        excluded = abs(1200.0 * b_med) > float(max_common_slope_db_per_octave)
        info["common_slope_excluded"] = float(excluded)
        if excluded:
            b_common = b_med
    sx, sx2 = float(np.std(X_all[base, 0])), float(np.std(X_all[base, 1]))
    # Share of the predicted variance (pooled over harmonics) that is the
    # slope common to all harmonics; x and x^2 - mean(x^2) are close to
    # orthogonal, so the variances of the two terms add.
    if np.sum(fitted) >= 3 and b_common == 0.0:
        b_med = info["common_slope_db_per_octave"] / 1200.0
        v_all = float(np.sum((coefs[fitted, 0] * sx) ** 2 + ((coefs[fitted, 1] - c_common) * sx2) ** 2))
        v_spec = float(np.sum(((coefs[fitted, 0] - b_med) * sx) ** 2 + ((coefs[fitted, 1] - c_common) * sx2) ** 2))
        if v_all > 1e-18:
            info["common_slope_share_of_prediction"] = float(np.clip(1.0 - v_spec / v_all, 0.0, 1.0))
    for j in np.where(fitted)[0]:
        b_j, c_j = coefs[j, 0] - b_common, coefs[j, 1] - c_common
        ok = np.isfinite(x) & np.isfinite(S[:, j])
        pred[ok, j] = X_all[ok, 0] * b_j + X_all[ok, 1] * c_j
        v1, v2 = (b_j * sx) ** 2, (c_j * sx2) ** 2
        if v1 + v2 > 0:
            order[j] = 1.0 if v1 >= v2 else 2.0
    return pred, order, info


def _phase_locking_value(x: np.ndarray, y: np.ndarray, order: int = 1) -> float:
    """|mean exp(i (order * phase_x - phase_y))|, phases from the analytic signals."""
    if hilbert is None:
        return np.nan
    x = _as_float_array(x)
    y = _as_float_array(y)
    n = min(x.size, y.size)
    if n < 10:
        return np.nan
    x = x[:n]
    y = y[:n]
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 10:
        return np.nan
    xv = _nan_interp_1d(np.where(valid, x, np.nan))
    yv = _nan_interp_1d(np.where(valid, y, np.nan))
    if np.nanstd(xv) <= 1e-12 or np.nanstd(yv) <= 1e-12:
        return np.nan
    try:
        phx = np.angle(hilbert(xv))
        phy = np.angle(hilbert(yv))
        return float(np.abs(np.nanmean(np.exp(1j * (int(order) * phx - phy))[valid])))
    except Exception:
        return np.nan


def _dominant_rate_hz(x, fs, low=2.0, high=15.0):
    """Frequency of the largest spectral peak of x between low and high Hz."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 16 or not np.isfinite(fs) or fs <= 0:
        return np.nan
    x = x - np.mean(x)
    n = int(2 ** np.ceil(np.log2(8 * x.size)))
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=n))
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (f >= low) & (f <= high)
    if not np.any(band):
        return np.nan
    return float(f[band][np.argmax(spec[band])])


def am_lag_after_fm_s(fm, am, fs, max_lag_s=0.25):
    """Time by which the AM component lags the FM component (seconds).

    VibratoScope 2.1.0 convention: positive values mean that AM follows FM.
    The cross-correlation is computed on the time-aligned series, with
    missing samples contributing zero. Because a periodic modulation repeats
    every period, the lag is searched within +/- half the dominant FM period
    (and within +/- max_lag_s), so the result lies in one unambiguous
    interval.

    2.2.0: each lag is normalised by its number of valid pairs, and the
    maximum is refined by a parabola through the three samples around it,
    so the result is not limited to multiples of the frame step. A constant
    input returns NaN.
    """
    fm = np.asarray(fm, dtype=float)
    am = np.asarray(am, dtype=float)
    n = min(fm.size, am.size)
    fm, am = fm[:n], am[:n]
    valid = np.isfinite(fm) & np.isfinite(am)
    if np.sum(valid) < 10 or not np.isfinite(fs) or fs <= 0:
        return np.nan
    x = np.where(valid, fm, np.nan)
    y = np.where(valid, am, np.nan)
    if np.nanstd(x) <= 1e-12 or np.nanstd(y) <= 1e-12:
        return np.nan
    x = np.where(valid, (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12), 0.0)
    y = np.where(valid, (y - np.nanmean(y)) / (np.nanstd(y) + 1e-12), 0.0)
    v = valid.astype(float)
    rate = _dominant_rate_hz(np.where(valid, fm, np.nan), fs)
    limit = float(max_lag_s)
    if np.isfinite(rate) and rate > 0:
        limit = min(limit, 0.5 / rate)
    kmax = max(1, int(np.floor(limit * fs)))
    kmax = min(kmax, n - 3)
    if kmax < 1:
        return np.nan

    def corr_at(k):
        if k >= 0:
            c = np.sum(x[:n - k] * y[k:])
            m = np.sum(v[:n - k] * v[k:])
        else:
            c = np.sum(x[-k:] * y[:n + k])
            m = np.sum(v[-k:] * v[:n + k])
        return c / m if m > 0 else -np.inf

    ks = np.arange(-kmax, kmax + 1)
    cs = np.array([corr_at(int(k)) for k in ks])
    i = int(np.argmax(cs))
    k = int(ks[i])
    best = float(k)
    if abs(k) + 1 <= n - 2:
        c0, c1, c2 = corr_at(k - 1), cs[i], corr_at(k + 1)
        den = c0 - 2.0 * c1 + c2
        if np.isfinite(den) and den < 0 and np.isfinite(c0) and np.isfinite(c2):
            best += float(np.clip(0.5 * (c0 - c2) / den, -0.5, 0.5))
    return float(best / fs)


def _plv_p_value(plv: float, n_cycles: float) -> float:
    """P(PLV >= plv) for phases that are independent from one vibrato cycle
    to the next (Rayleigh: exp(-N * PLV^2), N = number of vibrato cycles).

    The frame-wise phase differences are strongly correlated, so the number
    of frames must not be used. An unrelated oscillation whose frequency
    stays within about 1/duration of the vibrato rate is still phase-locked
    over the excerpt and cannot be rejected by any test of this kind.
    """
    if not (np.isfinite(plv) and np.isfinite(n_cycles)) or n_cycles < 1:
        return np.nan
    return float(min(1.0, np.exp(-float(n_cycles) * float(plv) ** 2)))


def _r_p_value(r: float, n_cycles: float) -> float:
    """Two-sided p-value of r with 2 independent values per vibrato cycle."""
    if not (np.isfinite(r) and np.isfinite(n_cycles)):
        return np.nan
    dof = 2.0 * float(n_cycles) - 2.0
    if dof < 1:
        return np.nan
    r = float(np.clip(r, -0.999999, 0.999999))
    tval = abs(r) * np.sqrt(dof / (1.0 - r * r))
    try:
        from scipy.stats import t as _student_t
        return float(2.0 * _student_t.sf(tval, dof))
    except Exception:
        return np.nan


def _order_components(fm: np.ndarray, am: np.ndarray) -> Dict[str, float]:
    """Amplitude, phase and variance share of the AM locked at 1x and 2x the FM phase.

    With phi(t) the analytic phase of the FM component (FM = cos phi),
    c_k = mean(AM * exp(-i k phi)); the component of AM at order k is
    2 |c_k| cos(k phi - theta_k) with theta_k = -angle(c_k). theta_1 is the
    phase by which AM lags FM (degrees, wrapped to [-180, 180]).
    """
    out = {"a1": np.nan, "a2": np.nan, "f1": np.nan, "f2": np.nan, "ph1": np.nan, "ph2": np.nan}
    if hilbert is None:
        return out
    fm = _as_float_array(fm)
    am = _as_float_array(am)
    if fm.size != am.size:
        return out
    valid = np.isfinite(fm) & np.isfinite(am)
    if np.sum(valid) < 20 or np.nanstd(fm[valid]) <= 1e-12:
        return out
    phi = np.angle(hilbert(_nan_interp_1d(np.where(valid, fm, np.nan))))
    a = am[valid] - np.mean(am[valid])
    var = float(np.var(a))
    for k, (ka, kf, kp) in ((1, ("a1", "f1", "ph1")), (2, ("a2", "f2", "ph2"))):
        c = np.mean(a * np.exp(-1j * k * phi[valid]))
        amp = 2.0 * abs(c)
        out[ka] = float(amp)
        out[kf] = float(np.clip(0.5 * amp ** 2 / var, 0.0, 1.0)) if var > 1e-18 else np.nan
        ph = -np.degrees(np.angle(c))
        out[kp] = float((ph + 180.0) % 360.0 - 180.0)
    return out


def _coupling_metrics(fm: np.ndarray, am: np.ndarray, fs: float, max_lag_s: float) -> Tuple[float, float, float]:
    return (
        _safe_corr(fm, am),
        am_lag_after_fm_s(fm, am, fs=fs, max_lag_s=max_lag_s),
        _phase_locking_value(fm, am),
    )


def _edge_keep_mask(times: np.ndarray, options: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    """Frames kept after removing the band-pass edge transients."""
    t = _as_float_array(times)
    keep = np.isfinite(t)
    if np.sum(keep) < 3:
        return keep, 0.0
    t0, t1 = float(np.nanmin(t)), float(np.nanmax(t))
    trim = min(float(options.get("edge_trim_s", 0.20)),
               float(options.get("edge_trim_max_fraction", 0.15)) * (t1 - t0))
    trim = max(0.0, trim)
    keep &= (t >= t0 + trim) & (t <= t1 - trim)
    return keep, trim


def analyze_source_filter_amfm(
    audio_signal: np.ndarray,
    sr: float,
    times: np.ndarray,
    f0_hz: np.ndarray,
    fm_component_cents: np.ndarray,
    options: Optional[Dict[str, Any]] = None,
    time_offset_s: Optional[float] = None,
) -> SourceFilterAMFMResult:
    """Source-filter AM/FM analysis.

    times, f0_hz: F0 contour (frame centres). fm_component_cents is used only
    when F0 cannot be converted to cents (the FM component is recomputed from
    F0 with this module's band-pass, once).

    time_offset_s (or options["f0_time_offset_s"]): audio time, in seconds
    from the first sample of audio_signal, that corresponds to times == 0.
    Use it whenever the F0 time axis was re-zeroed (for instance at the
    first voiced frame) while the audio was not. Default 0: times are
    already counted from the first audio sample. The returned times_s are
    on the F0 time axis.
    """
    opts = dict(SOURCE_FILTER_AMFM_DEFAULTS)
    if options:
        opts.update(options)
    if time_offset_s is not None:
        opts["f0_time_offset_s"] = float(time_offset_s)
    offset = _f0_time_offset(opts)

    times = _as_float_array(times)
    f0_hz = _as_float_array(f0_hz)
    fm = _as_float_array(fm_component_cents)
    n = min(times.size, f0_hz.size, fm.size)
    times = times[:n]
    f0_hz = f0_hz[:n]
    fm = fm[:n]

    valid_t = times[np.isfinite(times)]
    duration = float(np.nanmax(valid_t) - np.nanmin(valid_t)) if valid_t.size >= 2 else np.nan

    notes: List[str] = [
        "Experimental source-filter AM/FM module. Interpret cautiously, especially for commercial recordings or separated stems.",
        "Predicted AM is the part of each harmonic's level that is an instantaneous function of F0 (what a fixed spectral envelope predicts).",
    ]

    frame_times, harmonics, harmonic_freqs, harmonic_amps_db = _track_harmonic_amplitudes(
        audio_signal=audio_signal,
        sr=sr,
        target_times=times,
        f0_hz=f0_hz,
        options=opts,
    )

    n_audio = _as_float_array(audio_signal).size
    if valid_t.size >= 2 and np.isfinite(sr) and sr > 0:
        a0, a1 = -offset, n_audio / float(sr) - offset
        covered = max(0.0, min(a1, float(np.nanmax(valid_t))) - max(a0, float(np.nanmin(valid_t))))
        if np.isfinite(duration) and duration > 0 and covered < 0.9 * duration:
            notes.append(
                f"Audio covers only {100.0 * covered / duration:.0f} % of the F0 contour; "
                "check the time offset between F0 and audio.")

    f0_frames = _interp_to_times(times, f0_hz, frame_times)

    # Frames at the very ends of the F0 contour have windows that reach into
    # silence or into the neighbouring sound (a 6 dB step at an abrupt
    # onset). They are removed before filtering so that the step does not
    # ring through the band-pass.
    raw_edge = float(opts.get("raw_edge_exclude_s", 0.05))
    ok_ft = np.isfinite(f0_frames)
    if raw_edge > 0 and np.sum(ok_ft) > 10 and harmonic_amps_db.ndim == 2 and harmonic_amps_db.size:
        t_lo, t_hi = float(frame_times[ok_ft][0]), float(frame_times[ok_ft][-1])
        if (t_hi - t_lo) > 6.0 * raw_edge:
            drop = (frame_times < t_lo + raw_edge) | (frame_times > t_hi - raw_edge)
            harmonic_amps_db = harmonic_amps_db.copy()
            harmonic_freqs = harmonic_freqs.copy()
            harmonic_amps_db[drop, :] = np.nan
            harmonic_freqs[drop, :] = np.nan
    fs_track = _safe_sampling_rate(frame_times)
    if not np.isfinite(fs_track):
        fs_track = 1.0 / max(float(opts.get("step_ms", 5.0)) / 1000.0, 1e-6)

    low = float(opts.get("bandpass_low_hz", 2.0))
    high = float(opts.get("bandpass_high_hz", 15.0))
    order = int(opts.get("bandpass_order", 4))

    # FM component: cents re. median F0, band-passed once with this module's band.
    ok_f0 = np.isfinite(f0_frames) & (f0_frames > 0)
    if np.sum(ok_f0) >= 5:
        cents = np.full_like(f0_frames, np.nan)
        cents[ok_f0] = 1200.0 * np.log2(f0_frames[ok_f0] / np.median(f0_frames[ok_f0]))
        fm_comp = _bandpass(cents, fs_track, low, high, order)
    else:
        fm_comp = _interp_to_times(times, fm, frame_times)

    harmonic_centered = _center_harmonic_tracks(harmonic_amps_db)
    observed_am = _aggregate_harmonic_am(harmonic_centered)
    common_mode_am, harmonic_specific_am, _, _, _ = _common_and_harmonic_specific_am(harmonic_centered)
    harmonic_specific_rms = _harmonic_specific_rms_series(harmonic_specific_am)

    # Band-passed harmonic tracks; every summary below is computed from them.
    two_d = harmonic_centered.ndim == 2 and harmonic_centered.size > 0
    n_h = harmonic_centered.shape[1] if two_d else 0
    tracks_bp = np.full_like(harmonic_centered, np.nan, dtype=float)
    for j in range(n_h):
        if np.sum(np.isfinite(harmonic_centered[:, j])) >= 5:
            tracks_bp[:, j] = _bandpass(harmonic_centered[:, j], fs_track, low, high, order)

    keep, trim_s = _edge_keep_mask(frame_times, opts)

    observed_comp = _aggregate_harmonic_am(tracks_bp)
    common_mode_comp = _row_nanmedian(tracks_bp)
    harmonic_specific_rms_comp = _bandpass(harmonic_specific_rms, fs_track, low, high, order)

    harmonic_predicted, harmonic_order, pred_info = _predict_f0_locked_harmonic_am(
        tracks_bp, fm_comp, keep, float(opts.get("max_common_slope_db_per_octave", 18.0)))
    if pred_info.get("common_slope_excluded") == 1.0:
        notes.append(
            "A level change common to all harmonics and in phase with F0 (%.0f dB/octave equivalent) is too steep "
            "for a spectral-envelope tilt and was not attributed to the filter." % pred_info["common_slope_db_per_octave"])
    predicted_comp = _aggregate_harmonic_am(harmonic_predicted)
    if predicted_comp.size != observed_comp.size:
        predicted_comp = np.full_like(observed_comp, np.nan)
    residual_comp = observed_comp - predicted_comp
    predicted_am = predicted_comp.copy()
    residual_am = observed_am - predicted_am
    harmonic_residual = tracks_bp - harmonic_predicted

    def kept(x):
        x = _as_float_array(x)
        return x[keep] if x.size == keep.size else x

    obs_k, pred_k, res_k, fm_k = kept(observed_comp), kept(predicted_comp), kept(residual_comp), kept(fm_comp)

    fm_rate = _dominant_rate_hz(fm_k, fs_track, low, high)
    kept_duration = float(np.sum(keep) / fs_track) if np.isfinite(fs_track) and fs_track > 0 else np.nan
    n_cycles = float(fm_rate * kept_duration) if np.isfinite(fm_rate) and np.isfinite(kept_duration) else np.nan

    lag_search = float(opts.get("lag_search_s", 0.25))
    obs_r, obs_lag, obs_plv = _coupling_metrics(fm_k, obs_k, fs_track, lag_search)
    pred_r, pred_lag, pred_plv = _coupling_metrics(fm_k, pred_k, fs_track, lag_search)
    res_r, res_lag, res_plv = _coupling_metrics(fm_k, res_k, fs_track, lag_search)
    obs_plv2 = _phase_locking_value(fm_k, obs_k, order=2)
    comp = _order_components(fm_k, obs_k)

    obs_sd = _safe_std(obs_k)
    pred_sd = _safe_std(pred_k)
    res_sd = _safe_std(res_k)

    # Explained variance of the harmonic-mean series: 1 - var(residual)/var(observed),
    # clipped to [0, 1] (a negative value means the prediction adds variance).
    if np.isfinite(obs_sd) and obs_sd > 1e-9 and np.isfinite(res_sd):
        predicted_fraction = float(np.clip(1.0 - (res_sd ** 2) / (obs_sd ** 2), 0.0, 1.0))
    else:
        predicted_fraction = np.nan
    obs_pred_r = _safe_corr(obs_k, pred_k)

    # Pooled over harmonics.
    var_tot, var_res, per_h_sd = 0.0, 0.0, []
    if two_d:
        tk = tracks_bp[keep]
        rk = harmonic_residual[keep]
        for j in range(n_h):
            both = np.isfinite(tk[:, j]) & np.isfinite(rk[:, j])
            if np.sum(both) >= 10:
                var_tot += float(np.var(tk[both, j]))
                var_res += float(np.var(rk[both, j]))
            sd_j = _safe_std(tk[:, j])
            if np.isfinite(sd_j):
                per_h_sd.append(sd_j)
        _, _, common_mode_sd, harmonic_specific_sd, harmonic_specific_fraction = _common_and_harmonic_specific_am(tk)
    else:
        common_mode_sd = harmonic_specific_sd = harmonic_specific_fraction = np.nan
    level_rms_sd = float(np.sqrt(np.mean(np.square(per_h_sd)))) if per_h_sd else np.nan
    level_explained = float(np.clip(1.0 - var_res / var_tot, 0.0, 1.0)) if var_tot > 1e-12 else np.nan

    # ------------------------------------------------------------------
    # Coupling order and significance
    # ------------------------------------------------------------------
    alpha = float(opts.get("significance_alpha", 0.05))
    min_frac = float(opts.get("coupling_min_variance_fraction", 0.30))
    p_r = _r_p_value(obs_r, n_cycles)
    p_plv = _plv_p_value(obs_plv, n_cycles)
    p_plv2 = _plv_p_value(obs_plv2, n_cycles)
    low_am_thr = float(opts.get("low_am_threshold_db", 0.25))
    f1, f2 = comp["f1"], comp["f2"]
    if not (np.isfinite(f1) and np.isfinite(f2)) or not np.isfinite(obs_sd):
        coupling_order, coupling_sig = "not_available", None
    elif obs_sd < 0.2 * low_am_thr:
        # harmonic-mean AM below 0.05 dB: nothing to couple
        coupling_order, coupling_sig = "none_detected", False
    elif f1 >= f2 and f1 >= min_frac:
        coupling_order = "1x_vibrato_rate"
        coupling_sig = bool(np.isfinite(p_plv) and p_plv < alpha)
    elif f2 > f1 and f2 >= min_frac:
        coupling_order = "2x_vibrato_rate"
        coupling_sig = bool(np.isfinite(p_plv2) and p_plv2 < alpha)
    else:
        coupling_order, coupling_sig = "none_detected", False
    if coupling_order == "2x_vibrato_rate":
        notes.append("Observed AM is locked at twice the vibrato rate; r and lag at 1x do not describe it.")

    # ------------------------------------------------------------------
    # Reliability: harmonics and number of vibrato cycles
    # ------------------------------------------------------------------
    valid_harm_count = np.sum(np.any(np.isfinite(harmonic_amps_db), axis=0)) if harmonic_amps_db.size else 0
    min_h = int(opts.get("min_valid_harmonics", 3))
    c_low = float(opts.get("min_cycles_low", 3.0))
    c_good = float(opts.get("min_cycles_good", 8.0))
    if valid_harm_count < min_h:
        reliability = "low"
        notes.append("Too few valid harmonics were tracked for a robust source-filter estimate.")
    elif not np.isfinite(n_cycles) or n_cycles < c_low:
        reliability = "low"
        notes.append("Fewer than %.0f vibrato cycles after edge trimming; coupling values are not interpretable." % c_low)
    elif valid_harm_count < min_h + 3 or n_cycles < c_good:
        reliability = "moderate"
    else:
        reliability = "experimental_good"

    # ------------------------------------------------------------------
    # Descriptive label (machine strings unchanged)
    # ------------------------------------------------------------------
    # low: RMS over harmonics of the band-passed level SD below threshold.
    # Otherwise the share of the harmonic level variance that a fixed
    # spectral envelope predicts decides.
    thr_mostly = float(opts.get("filter_fraction_mostly", 0.60))
    thr_mixed = float(opts.get("filter_fraction_mixed", 0.25))
    if not np.isfinite(level_rms_sd):
        label = "undetermined"
        classification_basis = "insufficient_evidence"
    elif level_rms_sd < low_am_thr:
        label = "low_am_or_undetermined"
        classification_basis = "harmonic_level_sd_below_threshold"
    elif not np.isfinite(level_explained):
        label = "undetermined"
        classification_basis = "insufficient_evidence"
    elif (level_explained >= thr_mixed
          and np.isfinite(pred_info.get("common_slope_share_of_prediction", np.nan))
          and pred_info["common_slope_share_of_prediction"] >= float(opts.get("ambiguous_common_share", 0.80))):
        # The prediction is essentially one slope shared by all harmonics and
        # in phase with F0: an envelope tilt and a small level change of the
        # source or of the recording give the same magnitudes.
        label = "undetermined"
        classification_basis = "common_in_phase_slope_ambiguous"
        notes.append(
            "The F0-locked level change is nearly the same for all harmonics (%.0f dB/octave equivalent); "
            "an envelope tilt and a common level change in phase with F0 cannot be told apart."
            % pred_info["common_slope_db_per_octave"])
    elif level_explained >= thr_mostly:
        label = "mostly_filter_predicted_am"
        classification_basis = "envelope_predicted_fraction_high"
    elif level_explained >= thr_mixed:
        label = "mixed_filter_and_residual_am"
        classification_basis = "envelope_predicted_fraction_intermediate"
    else:
        label = "mostly_residual_or_unexplained_am"
        classification_basis = "not_predicted_by_fixed_envelope"

    if str(opts.get("tracking_method", "demodulation")).strip().lower() == "stft_peak":
        window_ms_used = float(opts.get("window_ms", 46.0))
    else:
        window_ms_used = 1000.0 * _analysis_window_s(f0_hz, opts)

    return SourceFilterAMFMResult(
        duration_s=duration,
        reliability_label=reliability,
        interpretation_label=label,
        times_s=frame_times,
        f0_hz=f0_frames,
        fm_component_cents=fm_comp,
        observed_am_db=observed_am,
        predicted_filter_am_db=predicted_am,
        residual_am_db=residual_am,

        common_mode_am_db=common_mode_am,
        harmonic_specific_rms_db=harmonic_specific_rms,
        harmonic_specific_tracks_db=harmonic_specific_am,

        observed_am_component_db=observed_comp,
        predicted_filter_am_component_db=predicted_comp,
        residual_am_component_db=residual_comp,

        common_mode_am_component_db=common_mode_comp,
        harmonic_specific_rms_component_db=harmonic_specific_rms_comp,
        harmonic_numbers=harmonics,
        harmonic_freqs_hz=harmonic_freqs,
        harmonic_amps_db=harmonic_amps_db,
        harmonic_predicted_db=harmonic_predicted,
        harmonic_residual_db=harmonic_residual,
        observed_fm_am_r=obs_r,
        observed_fm_am_lag_s=obs_lag,
        observed_fm_am_plv=obs_plv,
        predicted_fm_am_r=pred_r,
        predicted_fm_am_lag_s=pred_lag,
        predicted_fm_am_plv=pred_plv,
        residual_fm_am_r=res_r,
        residual_fm_am_lag_s=res_lag,
        residual_fm_am_plv=res_plv,
        observed_am_sd_db=obs_sd,
        predicted_am_sd_db=pred_sd,
        residual_am_sd_db=res_sd,
        predicted_fraction_of_observed_variance=predicted_fraction,
        common_mode_am_sd_db=common_mode_sd,
        harmonic_specific_am_sd_db=harmonic_specific_sd,
        harmonic_specific_fraction=harmonic_specific_fraction,
        classification_basis=classification_basis,
        interpretation_text=(
            "level changes in phase with F0 and nearly equal for all harmonics "
            "(envelope tilt or common level change: not distinguishable)"
            if classification_basis == "common_in_phase_slope_ambiguous"
            else INTERPRETATION_TEXT.get(label, "not_available")),
        harmonic_level_explained_fraction=level_explained,
        harmonic_level_rms_sd_db=level_rms_sd,
        observed_predicted_r=obs_pred_r,
        fm_rate_hz=fm_rate,
        n_vibrato_cycles=n_cycles,
        analysis_window_ms=window_ms_used,
        edge_trim_s=trim_s,
        f0_time_offset_s=offset,
        observed_fm_am_r_p=p_r,
        observed_fm_am_plv_p=p_plv,
        residual_fm_am_r_p=_r_p_value(res_r, n_cycles),
        residual_fm_am_plv_p=_plv_p_value(res_plv, n_cycles),
        observed_fm_am_phase_lag_deg=comp["ph1"],
        observed_am_1x_amplitude_db=comp["a1"],
        observed_am_2x_amplitude_db=comp["a2"],
        observed_am_1x_variance_fraction=f1,
        observed_am_2x_variance_fraction=f2,
        observed_am_2x_phase_deg=comp["ph2"],
        observed_fm_am_plv_2x=obs_plv2,
        observed_fm_am_plv_2x_p=p_plv2,
        observed_am_dominant_rate_hz=_dominant_rate_hz(obs_k, fs_track, low, high),
        coupling_order_label=coupling_order,
        coupling_significant=coupling_sig,
        harmonic_dominant_order=harmonic_order,
        common_f0_locked_slope_db_per_octave=pred_info.get("common_slope_db_per_octave", np.nan),
        common_f0_locked_slope_excluded=(None if not np.isfinite(pred_info.get("common_slope_excluded", np.nan)) else bool(pred_info["common_slope_excluded"])),
        keep_mask=keep,
        notes=notes,
    )


def analyze_source_filter_amfm_from_dynamics(
    dynamics_result: Any,
    audio_signal: np.ndarray,
    sr: float,
    options: Optional[Dict[str, Any]] = None,
    time_offset_s: Optional[float] = None,
) -> SourceFilterAMFMResult:
    """See analyze_source_filter_amfm. time_offset_s is the audio time (s from
    the first sample of audio_signal) of dynamics_result.times_uniform == 0."""
    times = getattr(dynamics_result, "times_uniform", None)
    f0_hz = getattr(dynamics_result, "pitch_uniform_hz", None)
    fm = getattr(dynamics_result, "vibrato_component_cents", None)
    if times is None or f0_hz is None or fm is None:
        raise ValueError("dynamics_result must contain times_uniform, pitch_uniform_hz, and vibrato_component_cents.")
    return analyze_source_filter_amfm(
        audio_signal=audio_signal,
        sr=sr,
        times=times,
        f0_hz=f0_hz,
        fm_component_cents=fm,
        options=options,
        time_offset_s=time_offset_s,
    )


def source_filter_amfm_result_to_dict(result: SourceFilterAMFMResult) -> Dict[str, Any]:
    """
    Convert SourceFilterAMFMResult to a CSV/GUI-friendly dictionary.

    This function intentionally keeps the original SFAMFM_* keys and adds
    compatibility aliases. The goal is to prevent the GUI, batch summary, or
    future reports from missing values when a slightly different key name is used.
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

    def _valid_harmonics() -> int:
        try:
            if result.harmonic_amps_db.size:
                return int(np.sum(np.any(np.isfinite(result.harmonic_amps_db), axis=0)))
        except Exception:
            pass
        return 0

    notes_text = " | ".join(str(x) for x in getattr(result, "notes", []) if str(x).strip())

    observed_sd = _scalar(result.observed_am_sd_db)
    predicted_sd = _scalar(result.predicted_am_sd_db)
    residual_sd = _scalar(result.residual_am_sd_db)
    predicted_fraction = _scalar(result.predicted_fraction_of_observed_variance)

    common_sd = _scalar(getattr(result, "common_mode_am_sd_db", np.nan))
    harmonic_specific_sd = _scalar(getattr(result, "harmonic_specific_am_sd_db", np.nan))
    harmonic_specific_fraction = _scalar(getattr(result, "harmonic_specific_fraction", np.nan))
    classification_basis = _text(getattr(result, "classification_basis", "not_available"))

    # Optional component SDs computed from the band-passed decomposition series.
    common_component_sd = _safe_std(getattr(result, "common_mode_am_component_db", np.array([], dtype=float)))
    harmonic_specific_component_sd = _safe_std(
        getattr(result, "harmonic_specific_rms_component_db", np.array([], dtype=float))
    )

    out = {
        "SFAMFM_Duration_s": _scalar(result.duration_s),
        "SFAMFM_ReliabilityLabel": _text(result.reliability_label),
        "SFAMFM_InterpretationLabel": _text(result.interpretation_label),

        # Main AM decomposition
        "SFAMFM_ObservedAM_SD_dB": observed_sd,
        "SFAMFM_PredictedFilterAM_SD_dB": predicted_sd,
        "SFAMFM_ResidualAM_SD_dB": residual_sd,
        "SFAMFM_PredictedFractionOfObservedVariance": predicted_fraction,

        # Common-mode vs harmonic-specific decomposition
        "SFAMFM_CommonModeAM_SD_dB": common_sd,
        "SFAMFM_HarmonicSpecificAM_SD_dB": harmonic_specific_sd,
        "SFAMFM_HarmonicSpecificFraction": harmonic_specific_fraction,
        "SFAMFM_ClassificationBasis": classification_basis,

        # Band-passed decomposition summaries
        "SFAMFM_CommonModeAM_ComponentSD_dB": common_component_sd,
        "SFAMFM_HarmonicSpecificRMS_ComponentSD_dB": harmonic_specific_component_sd,

        # Coupling metrics
        "SFAMFM_Observed_FM_AM_r": _scalar(result.observed_fm_am_r),
        "SFAMFM_Observed_FM_AM_Lag_s": _scalar(result.observed_fm_am_lag_s),
        "SFAMFM_Observed_FM_AM_PLV": _scalar(result.observed_fm_am_plv),

        "SFAMFM_Predicted_FM_AM_r": _scalar(result.predicted_fm_am_r),
        "SFAMFM_Predicted_FM_AM_Lag_s": _scalar(result.predicted_fm_am_lag_s),
        "SFAMFM_Predicted_FM_AM_PLV": _scalar(result.predicted_fm_am_plv),

        "SFAMFM_Residual_FM_AM_r": _scalar(result.residual_fm_am_r),
        "SFAMFM_Residual_FM_AM_Lag_s": _scalar(result.residual_fm_am_lag_s),
        "SFAMFM_Residual_FM_AM_PLV": _scalar(result.residual_fm_am_plv),

        "SFAMFM_ValidHarmonics": _valid_harmonics(),

        # ---- 2.2.0 ----
        "SFAMFM_InterpretationText": _text(getattr(result, "interpretation_text", None)),
        "SFAMFM_HarmonicLevel_RMS_SD_dB": _scalar(getattr(result, "harmonic_level_rms_sd_db", np.nan)),
        "SFAMFM_HarmonicLevelExplainedFraction": _scalar(getattr(result, "harmonic_level_explained_fraction", np.nan)),
        "SFAMFM_ObservedPredicted_r": _scalar(getattr(result, "observed_predicted_r", np.nan)),
        "SFAMFM_FM_Rate_Hz": _scalar(getattr(result, "fm_rate_hz", np.nan)),
        "SFAMFM_VibratoCycles": _scalar(getattr(result, "n_vibrato_cycles", np.nan)),
        "SFAMFM_AnalysisWindow_ms": _scalar(getattr(result, "analysis_window_ms", np.nan)),
        "SFAMFM_EdgeTrim_s": _scalar(getattr(result, "edge_trim_s", np.nan)),
        "SFAMFM_F0TimeOffset_s": _scalar(getattr(result, "f0_time_offset_s", np.nan)),
        "SFAMFM_Observed_FM_AM_r_p": _scalar(getattr(result, "observed_fm_am_r_p", np.nan)),
        "SFAMFM_Observed_FM_AM_PLV_p": _scalar(getattr(result, "observed_fm_am_plv_p", np.nan)),
        "SFAMFM_Residual_FM_AM_r_p": _scalar(getattr(result, "residual_fm_am_r_p", np.nan)),
        "SFAMFM_Residual_FM_AM_PLV_p": _scalar(getattr(result, "residual_fm_am_plv_p", np.nan)),
        "SFAMFM_Observed_FM_AM_PhaseLag_deg": _scalar(getattr(result, "observed_fm_am_phase_lag_deg", np.nan)),
        "SFAMFM_Observed_AM_1x_Amplitude_dB": _scalar(getattr(result, "observed_am_1x_amplitude_db", np.nan)),
        "SFAMFM_Observed_AM_2x_Amplitude_dB": _scalar(getattr(result, "observed_am_2x_amplitude_db", np.nan)),
        "SFAMFM_Observed_AM_1x_VarianceFraction": _scalar(getattr(result, "observed_am_1x_variance_fraction", np.nan)),
        "SFAMFM_Observed_AM_2x_VarianceFraction": _scalar(getattr(result, "observed_am_2x_variance_fraction", np.nan)),
        "SFAMFM_Observed_AM_2x_Phase_deg": _scalar(getattr(result, "observed_am_2x_phase_deg", np.nan)),
        "SFAMFM_Observed_FM_AM_PLV_2x": _scalar(getattr(result, "observed_fm_am_plv_2x", np.nan)),
        "SFAMFM_Observed_FM_AM_PLV_2x_p": _scalar(getattr(result, "observed_fm_am_plv_2x_p", np.nan)),
        "SFAMFM_Observed_AM_DominantRate_Hz": _scalar(getattr(result, "observed_am_dominant_rate_hz", np.nan)),
        "SFAMFM_CouplingOrder": _text(getattr(result, "coupling_order_label", None)),
        "SFAMFM_CouplingSignificant": (
            "not_available" if getattr(result, "coupling_significant", None) is None
            else bool(getattr(result, "coupling_significant"))),
        "SFAMFM_Notes": notes_text,
    }

    # Compatibility aliases.
    # These do not change the analysis. They only protect GUI/report code from
    # small naming variations.
    out.update({
        "SFAMFM_PredictedAM_SD_dB": predicted_sd,
        "SFAMFM_FilterPredictedAM_SD_dB": predicted_sd,
        "SFAMFM_PredictedVarianceFraction": predicted_fraction,
        "SFAMFM_FilterPredictedVarianceFraction": predicted_fraction,

        "SFAMFM_CommonModeSD_dB": common_sd,
        "SFAMFM_HarmonicSpecificSD_dB": harmonic_specific_sd,
        "SFAMFM_HarmonicSpecificFraction_0_1": harmonic_specific_fraction,

        "SFAMFM_ObservedFMAM_r": out["SFAMFM_Observed_FM_AM_r"],
        "SFAMFM_ObservedFMAM_Lag_s": out["SFAMFM_Observed_FM_AM_Lag_s"],
        "SFAMFM_ObservedFMAM_PLV": out["SFAMFM_Observed_FM_AM_PLV"],

        "SFAMFM_PredictedFMAM_r": out["SFAMFM_Predicted_FM_AM_r"],
        "SFAMFM_PredictedFMAM_Lag_s": out["SFAMFM_Predicted_FM_AM_Lag_s"],
        "SFAMFM_PredictedFMAM_PLV": out["SFAMFM_Predicted_FM_AM_PLV"],

        "SFAMFM_ResidualFMAM_r": out["SFAMFM_Residual_FM_AM_r"],
        "SFAMFM_ResidualFMAM_Lag_s": out["SFAMFM_Residual_FM_AM_Lag_s"],
        "SFAMFM_ResidualFMAM_PLV": out["SFAMFM_Residual_FM_AM_PLV"],
    })

    return out


def source_filter_amfm_series_to_dataframe(result: SourceFilterAMFMResult) -> pd.DataFrame:
    """
    Export time-series outputs for the experimental source-filter AM/FM module.

    The original observed/predicted/residual series are preserved.
    This version also exports common-mode and harmonic-specific RMS series when
    available.
    """

    common_mode_am_db = getattr(result, "common_mode_am_db", np.array([], dtype=float))
    harmonic_specific_rms_db = getattr(result, "harmonic_specific_rms_db", np.array([], dtype=float))
    common_mode_am_component_db = getattr(result, "common_mode_am_component_db", np.array([], dtype=float))
    harmonic_specific_rms_component_db = getattr(result, "harmonic_specific_rms_component_db", np.array([], dtype=float))

    n = min(
        result.times_s.size,
        result.f0_hz.size,
        result.fm_component_cents.size,
        result.observed_am_db.size,
        result.predicted_filter_am_db.size,
        result.residual_am_db.size,
        result.observed_am_component_db.size,
        result.predicted_filter_am_component_db.size,
        result.residual_am_component_db.size,
    )

    optional_lengths = [
        common_mode_am_db.size,
        harmonic_specific_rms_db.size,
        common_mode_am_component_db.size,
        harmonic_specific_rms_component_db.size,
    ]
    optional_lengths = [x for x in optional_lengths if x > 0]
    if optional_lengths:
        n = min(n, *optional_lengths)

    columns = [
        "time_s",
        "f0_hz",
        "fm_component_cents",
        "observed_am_db",
        "predicted_filter_am_db",
        "residual_am_db",
        "common_mode_am_db",
        "harmonic_specific_rms_db",
        "observed_am_component_db",
        "predicted_filter_am_component_db",
        "residual_am_component_db",
        "common_mode_am_component_db",
        "harmonic_specific_rms_component_db",
        "used_for_summary",
    ]

    if n == 0:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame({
        "time_s": result.times_s[:n],
        "f0_hz": result.f0_hz[:n],
        "fm_component_cents": result.fm_component_cents[:n],

        "observed_am_db": result.observed_am_db[:n],
        "predicted_filter_am_db": result.predicted_filter_am_db[:n],
        "residual_am_db": result.residual_am_db[:n],

        "common_mode_am_db": common_mode_am_db[:n],
        "harmonic_specific_rms_db": harmonic_specific_rms_db[:n],

        "observed_am_component_db": result.observed_am_component_db[:n],
        "predicted_filter_am_component_db": result.predicted_filter_am_component_db[:n],
        "residual_am_component_db": result.residual_am_component_db[:n],

        "common_mode_am_component_db": common_mode_am_component_db[:n],
        "harmonic_specific_rms_component_db": harmonic_specific_rms_component_db[:n],
        # 2.2.0: False in the edge zones excluded from SD, r, PLV and lag.
        "used_for_summary": (
            np.asarray(result.keep_mask, dtype=bool)[:n]
            if getattr(result, "keep_mask", np.array([])).size >= n else np.ones(n, dtype=bool)),
    })


def source_filter_amfm_harmonics_to_dataframe(result: SourceFilterAMFMResult) -> pd.DataFrame:
    if result.harmonic_amps_db.size == 0:
        return pd.DataFrame(columns=["time_s", "harmonic", "harmonic_freq_hz", "observed_amp_db", "predicted_amp_db", "residual_amp_db"])
    rows = []
    n_t, n_h = result.harmonic_amps_db.shape
    for i in range(n_t):
        for j in range(n_h):
            rows.append({
                "time_s": result.times_s[i] if i < result.times_s.size else np.nan,
                "harmonic": int(result.harmonic_numbers[j]) if j < result.harmonic_numbers.size else j + 1,
                "harmonic_freq_hz": result.harmonic_freqs_hz[i, j],
                "observed_amp_db": result.harmonic_amps_db[i, j],
                "predicted_amp_db": result.harmonic_predicted_db[i, j] if result.harmonic_predicted_db.size else np.nan,
                "residual_amp_db": result.harmonic_residual_db[i, j] if result.harmonic_residual_db.size else np.nan,
            })
    return pd.DataFrame(rows)


def _wrap_text(text: str, width: int = 58) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(str(text), width=width)) or str(text)


def _format_p(value: Any) -> str:
    try:
        value = float(value)
    except Exception:
        return "N/A"
    if not np.isfinite(value):
        return "N/A"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


_RELIABILITY_TEXT = {
    "low": "low",
    "moderate": "moderate",
    "experimental_good": "adequate (experimental method)",
}
_COUPLING_TEXT = {
    "1x_vibrato_rate": "at the vibrato rate (1x)",
    "2x_vibrato_rate": "at twice the vibrato rate (2x)",
    "none_detected": "none detected",
    "not_available": "not available",
}


def plot_source_filter_amfm_panel(
    result: SourceFilterAMFMResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> Optional[str]:
    if plt is None or GridSpec is None:
        return save_path

    bg, panel, fg, sub = "#07111f", "#0a1728", "#edf4ff", "#9fb5d6"
    c_fm, c_obs, c_pred, c_res = "#38d8ff", "#ffb703", "#5ee27a", "#ff7a70"

    fig = plt.figure(figsize=(15.5, 10.8), facecolor=bg)
    gs = GridSpec(2, 2, figure=fig, left=0.065, right=0.965, top=0.885, bottom=0.105, wspace=0.24, hspace=0.36)
    fig.text(0.5, 0.965, "Experimental Source-filter AM/FM Analysis", ha="center", va="top", fontsize=20, fontweight="bold", color=fg)
    if filename:
        import os as _os
        fig.text(0.5, 0.925, _os.path.basename(str(filename)), ha="center", va="top", fontsize=10.5, color=sub)
    fig.text(0.035, 0.972, "VibratoScope", ha="left", va="top", fontsize=12.5, fontweight="bold", color="#dbeafe")

    def style(ax, title, xlabel=None, ylabel=None):
        ax.set_facecolor(panel)
        if title:
            ax.set_title(title, fontsize=12, fontweight="bold", color=fg, pad=9)
        if xlabel:
            ax.set_xlabel(xlabel, color=fg, fontsize=10)
        if ylabel:
            ax.set_ylabel(ylabel, color=fg, fontsize=10)
        ax.tick_params(colors=fg, labelsize=9)
        ax.grid(True, alpha=0.30, color="#35506d", linestyle="--", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#365f8a")

    def legend(ax, **kw):
        leg = ax.legend(fontsize=8, **kw)
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color(fg)

    t = np.asarray(result.times_s, dtype=float)
    keep = np.asarray(getattr(result, "keep_mask", np.array([], dtype=bool)), dtype=bool)
    if keep.size != t.size:
        keep = np.ones(t.size, dtype=bool)

    def shade_edges(ax):
        if t.size and np.any(keep) and not np.all(keep):
            tk = t[keep]
            ax.axvspan(float(np.nanmin(t)), float(tk[0]), color="#94a3b8", alpha=0.16, linewidth=0)
            ax.axvspan(float(tk[-1]), float(np.nanmax(t)), color="#94a3b8", alpha=0.16, linewidth=0)

    # ---- Panel 1: FM (cents) and AM (dB) on separate axes ----------------
    sub_gs = gs[0, 0].subgridspec(2, 1, hspace=0.10)
    ax1a = fig.add_subplot(sub_gs[0])
    ax1b = fig.add_subplot(sub_gs[1], sharex=ax1a)
    style(ax1a, "FM and AM components (2-15 Hz band; shaded edges excluded)", None, "FM (cents)")
    style(ax1b, "", "Time (s)", "AM (dB)")
    ax1a.tick_params(labelbottom=False)
    if t.size:
        ax1a.plot(t, result.fm_component_cents, color=c_fm, linewidth=1.4)
        ax1b.plot(t, result.observed_am_component_db, color=c_obs, linewidth=1.8, label="Observed (mean of harmonics)")
        ax1b.plot(t, result.predicted_filter_am_component_db, color=c_pred, linewidth=1.3, label="Predicted by fixed envelope")
        ax1b.plot(t, result.residual_am_component_db, color=c_res, linewidth=1.0, linestyle="--", label="Remainder")
        shade_edges(ax1a)
        shade_edges(ax1b)
        legend(ax1b, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=True)

    # ---- Panel 2: observed vs predicted, equal scales ---------------------
    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2, "Harmonic-mean AM: observed vs envelope prediction",
          "Observed AM (dB)", "Predicted AM (dB)")
    obs = np.asarray(result.observed_am_component_db, dtype=float)
    pred = np.asarray(result.predicted_filter_am_component_db, dtype=float)
    if obs.size == keep.size and pred.size == keep.size:
        valid = keep & np.isfinite(obs) & np.isfinite(pred)
    else:
        valid = np.zeros(0, dtype=bool)
    if np.sum(valid) >= 3:
        lim = 1.08 * float(max(np.max(np.abs(obs[valid])), np.max(np.abs(pred[valid])), 0.05))
        ax2.plot([-lim, lim], [-lim, lim], color="#94a3b8", linewidth=1.0, linestyle=":", label="y = x")
        ax2.scatter(obs[valid], pred[valid], s=14, alpha=0.75, color=c_fm, edgecolors="none")
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_aspect("equal", adjustable="box")
        r_txt = _format_value(getattr(result, "observed_predicted_r", np.nan), ".3f")
        ev_txt = _format_value(result.predicted_fraction_of_observed_variance, ".2f")
        ax2.text(0.04, 0.96, f"r (observed, predicted) = {r_txt}\nexplained variance = {ev_txt}",
                 transform=ax2.transAxes, ha="left", va="top", color=fg, fontsize=9.5,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1d31", edgecolor="#3a638d", alpha=0.9))
        legend(ax2, loc="lower right")
    else:
        ax2.text(0.5, 0.5, "not available", transform=ax2.transAxes, ha="center", va="center", color=sub)

    # ---- Panel 3: all tracked harmonics -----------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    A = np.asarray(result.harmonic_amps_db, dtype=float)
    tracked = [j for j in range(A.shape[1])] if A.ndim == 2 and A.size else []
    tracked = [j for j in tracked if np.any(np.isfinite(A[:, j]))]
    style(ax3, f"Harmonic level tracks (all {len(tracked)} tracked harmonics)", "Time (s)", "Level re. harmonic mean (dB)")
    if tracked:
        centered = _center_harmonic_tracks(A)
        cmap = plt.get_cmap("viridis")
        hn = np.asarray(result.harmonic_numbers, dtype=int)
        h_lo, h_hi = int(hn[tracked[0]]), int(hn[tracked[-1]])
        for j in tracked:
            frac = 0.30 + 0.70 * ((hn[j] - h_lo) / max(1, h_hi - h_lo))
            ax3.plot(t, centered[:, j], linewidth=1.1, alpha=0.9, color=cmap(frac))
        import matplotlib as _mpl
        sm = _mpl.cm.ScalarMappable(norm=_mpl.colors.Normalize(vmin=h_lo, vmax=max(h_hi, h_lo + 1)),
                                    cmap=_mpl.colors.ListedColormap(cmap(np.linspace(0.30, 1.0, 256))))
        cb = fig.colorbar(sm, ax=ax3, pad=0.015, fraction=0.045)
        cb.set_label("Harmonic number", color=fg, fontsize=9)
        cb.set_ticks(sorted(set([h_lo, h_hi] + list(range(h_lo, h_hi + 1, max(1, (h_hi - h_lo) // 5))))))
        cb.ax.tick_params(colors=fg, labelsize=8)
        cb.outline.set_edgecolor("#365f8a")

    # ---- Panel 4: text -----------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(panel)
    ax4.axis("off")
    lag = getattr(result, "observed_fm_am_lag_s", np.nan)
    lag_txt = f"{1000.0 * lag:+.1f} ms" if np.isfinite(lag) else "N/A"
    sig = getattr(result, "coupling_significant", None)
    sig_txt = "not available" if sig is None else ("yes" if sig else "no")
    order_label = getattr(result, "coupling_order_label", "not_available")
    lines = [
        ("Summary: " + getattr(result, "interpretation_text", INTERPRETATION_TEXT.get(result.interpretation_label, "not available")), True),
        (f"Data adequacy: {_RELIABILITY_TEXT.get(result.reliability_label, result.reliability_label)}"
         f"  |  {_format_value(getattr(result, 'n_vibrato_cycles', np.nan), '.1f')} vibrato cycles"
         f"  |  window {_format_value(getattr(result, 'analysis_window_ms', np.nan), '.0f')} ms", False),
        ("", False),
        (f"Harmonic level SD (RMS over harmonics): {_format_value(getattr(result, 'harmonic_level_rms_sd_db', np.nan))} dB", False),
        (f"  predicted by a fixed spectral envelope: {_format_value(100.0 * getattr(result, 'harmonic_level_explained_fraction', np.nan), '.0f')} % of variance", False),
        (f"Common to all harmonics, SD: {_format_value(result.common_mode_am_sd_db)} dB", False),
        (f"Harmonic-specific, mean SD: {_format_value(result.harmonic_specific_am_sd_db)} dB", False),
        ("", False),
        (f"Harmonic-mean AM, SD: observed {_format_value(result.observed_am_sd_db)} dB, "
         f"predicted {_format_value(result.predicted_am_sd_db)} dB, remainder {_format_value(result.residual_am_sd_db)} dB", False),
        ("", False),
        (f"AM-FM coupling of the observed AM: {_COUPLING_TEXT.get(order_label, order_label)}", False),
        (f"  variance share at 1x: {_format_value(100.0 * getattr(result, 'observed_am_1x_variance_fraction', np.nan), '.0f')} %,"
         f" at 2x: {_format_value(100.0 * getattr(result, 'observed_am_2x_variance_fraction', np.nan), '.0f')} %", False),
        (f"  r = {_format_value(result.observed_fm_am_r, '.3f')} (p {_format_p(getattr(result, 'observed_fm_am_r_p', np.nan))}),"
         f" PLV 1x = {_format_value(result.observed_fm_am_plv, '.3f')} (p {_format_p(getattr(result, 'observed_fm_am_plv_p', np.nan))}),"
         f" PLV 2x = {_format_value(getattr(result, 'observed_fm_am_plv_2x', np.nan), '.3f')}", False),
        (f"  AM after FM by {lag_txt} ({_format_value(getattr(result, 'observed_fm_am_phase_lag_deg', np.nan), '+.0f')} deg at 1x);"
         f" significant at 5 %: {sig_txt}", False),
        ("  p-values assume one independent phase per vibrato cycle.", False),
    ]
    y = 0.97
    for text, wrap in lines:
        if not text:
            y -= 0.030
            continue
        shown = _wrap_text(text, 76) if wrap else text
        ax4.text(0.0, y, shown, transform=ax4.transAxes, ha="left", va="top", fontsize=9.6, color=fg,
                 fontweight="bold" if wrap else "normal")
        y -= 0.062 * (shown.count("\n") + 1)

    fig.text(
        0.065,
        0.022,
        "Experimental research descriptor. \"Predicted\" means compatible with harmonics moving through a fixed spectral envelope; "
        "it does not prove the mechanism. Recording conditions also contribute.",
        ha="left",
        va="bottom",
        fontsize=9.0,
        color="#fbbf24",
    )

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    if show_figure:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def _format_value(value: Any, fmt: str = ".2f") -> str:
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return format(value, fmt)
    except Exception:
        return "N/A"
