from __future__ import annotations

"""
vibrato_source_filter_amfm.py
=============================

Experimental source-filter AM/FM coupling module for VibratoScope 2.0.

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
    from scipy.signal import stft, butter, filtfilt, hilbert
except Exception:  # pragma: no cover
    stft = None
    butter = None
    filtfilt = None
    hilbert = None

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


def _track_harmonic_amplitudes(
    audio_signal: np.ndarray,
    sr: float,
    target_times: np.ndarray,
    f0_hz: np.ndarray,
    options: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freqs, frame_times, mag = _compute_stft_magnitude(audio_signal, sr, options)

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


def _predict_filter_am_from_harmonics(
    frame_times: np.ndarray,
    f0_frames: np.ndarray,
    harmonic_numbers: np.ndarray,
    harmonic_freqs: np.ndarray,
    harmonic_amps_db: np.ndarray,
    options: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Approximate predicted AM from harmonic-resonance interaction.

    The method estimates a slow median spectral envelope as a function of
    frequency using all harmonic samples. Then it predicts each harmonic's
    amplitude change from the local slope of that envelope and the instantaneous
    harmonic frequency displacement caused by f0 modulation.
    """
    H = np.asarray(harmonic_numbers, dtype=int)
    F = np.asarray(harmonic_freqs, dtype=float)
    A = np.asarray(harmonic_amps_db, dtype=float)

    if A.size == 0 or F.size == 0:
        return np.empty_like(A), np.array([], dtype=float), np.array([], dtype=float)

    valid = np.isfinite(F) & np.isfinite(A)
    if np.sum(valid) < max(10, int(options.get("min_valid_harmonics", 3))):
        return np.full_like(A, np.nan), np.array([], dtype=float), np.array([], dtype=float)

    # 2.1.0: the spectral envelope is sampled once per harmonic, at the
    # harmonic's mean frequency and mean level, and its slope (dB/Hz) is
    # taken between neighbouring harmonics. The 2.0.x envelope binned all
    # harmonic samples on a fine frequency grid; bins between harmonics were
    # empty, so the envelope was a staircase whose slope at each harmonic
    # was close to zero and the predicted filter AM was nearly null (for a
    # single resonance at 700 Hz it explained 1-2 % of the observed AM
    # variance). The envelope is resolved only at multiples of f0, so a
    # resonance narrower than the harmonic spacing is not represented.
    h_freq = np.full(A.shape[1], np.nan)
    h_amp = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        vj = np.isfinite(F[:, j]) & np.isfinite(A[:, j])
        if np.sum(vj) >= 3:
            h_freq[j] = float(np.mean(F[vj, j]))
            h_amp[j] = float(np.mean(A[vj, j]))
    ok_h = np.isfinite(h_freq) & np.isfinite(h_amp)
    if np.sum(ok_h) < 4:
        return np.full_like(A, np.nan), np.array([], dtype=float), np.array([], dtype=float)
    order_h = np.argsort(h_freq[ok_h])
    centers = h_freq[ok_h][order_h]
    env = h_amp[ok_h][order_h]
    slope = np.gradient(env, centers)

    # Reference f0 is the median f0 of the analyzed excerpt.
    f0_ref = float(np.nanmedian(f0_frames[np.isfinite(f0_frames) & (f0_frames > 0)])) if np.any(np.isfinite(f0_frames) & (f0_frames > 0)) else np.nan
    if not np.isfinite(f0_ref) or f0_ref <= 0:
        return np.full_like(A, np.nan), centers, env

    pred = np.full_like(A, np.nan, dtype=float)
    for j, h in enumerate(H):
        ref_freq = h * f0_ref
        if ref_freq < centers[0] or ref_freq > centers[-1]:
            continue
        local_slope = float(np.interp(ref_freq, centers, slope))
        for i, f0 in enumerate(f0_frames):
            if not np.isfinite(f0):
                continue
            freq_delta = h * (f0 - f0_ref)
            pred[i, j] = local_slope * freq_delta

    # Center predicted tracks harmonic-wise so they describe modulation around zero.
    for j in range(pred.shape[1]):
        valid_j = np.isfinite(pred[:, j])
        if np.any(valid_j):
            pred[:, j] -= np.nanmean(pred[valid_j, j])

    return pred, centers, env


def _aggregate_harmonic_am(harmonic_amps_db: np.ndarray) -> np.ndarray:
    A = np.asarray(harmonic_amps_db, dtype=float)
    if A.size == 0:
        return np.array([], dtype=float)
    out = np.full(A.shape[0], np.nan, dtype=float)
    for i in range(A.shape[0]):
        row = A[i, :]
        valid = np.isfinite(row)
        if np.any(valid):
            # Average in dB after centering each harmonic globally later.
            out[i] = float(np.nanmean(row[valid]))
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


def _common_and_harmonic_specific_am(harmonic_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Decompose tracked harmonic amplitude modulation into:

    1. common_mode(t): modulation shared by the tracked harmonics.
       This is closer to global/source-level AM or recording-level AM.

    2. harmonic_specific(t, h): differential harmonic modulation after
       removing the common mode. This is the part most compatible with
       harmonic-resonance/source-filter interaction.

    This is still an experimental acoustic descriptor. It does not prove
    physiological source-level or filter-level mechanisms by itself.
    """
    A = np.asarray(harmonic_centered, dtype=float)
    if A.size == 0 or A.ndim != 2:
        return np.array([], dtype=float), np.empty((0, 0), dtype=float), np.nan, np.nan, np.nan

    common = np.full(A.shape[0], np.nan, dtype=float)
    for i in range(A.shape[0]):
        row = A[i, :]
        valid = np.isfinite(row)
        if np.any(valid):
            common[i] = float(np.nanmedian(row[valid]))

    specific = A - common[:, None]

    common_sd = _safe_std(common)

    # RMS-like average SD across harmonic-specific tracks
    specific_sds = []
    for j in range(specific.shape[1]):
        sd_j = _safe_std(specific[:, j])
        if np.isfinite(sd_j):
            specific_sds.append(sd_j)

    specific_sd = float(np.nanmean(specific_sds)) if specific_sds else np.nan

    if np.isfinite(common_sd) and np.isfinite(specific_sd) and (common_sd + specific_sd) > 1e-12:
        frac = float(specific_sd / (common_sd + specific_sd))
    else:
        frac = np.nan

    return common, specific, common_sd, specific_sd, frac

def _harmonic_specific_rms_series(harmonic_specific_am: np.ndarray) -> np.ndarray:
    """
    Convert the harmonic-specific AM matrix into one time series.

    The harmonic-specific matrix contains differential harmonic modulation after
    removing the common mode. Because positive and negative values can cancel if
    averaged directly, this function uses an RMS-like value per time frame.

    This is an experimental descriptor. It is intended for visualization and
    export, not as proof of a physiological mechanism.
    """
    A = np.asarray(harmonic_specific_am, dtype=float)

    if A.size == 0 or A.ndim != 2:
        return np.array([], dtype=float)

    out = np.full(A.shape[0], np.nan, dtype=float)

    for i in range(A.shape[0]):
        row = A[i, :]
        valid = np.isfinite(row)
        if np.any(valid):
            out[i] = float(np.sqrt(np.nanmean(row[valid] ** 2)))

    return out


def _phase_locking_value(x: np.ndarray, y: np.ndarray) -> float:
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
        return float(np.abs(np.nanmean(np.exp(1j * (phx - phy)))))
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
    missing samples contributing zero (2.0.x removed missing samples
    before correlating, which shifted the two series against each other
    whenever a gap occurred). Because a periodic modulation repeats every
    period, the lag is searched within +/- half the dominant FM period (and
    within +/- max_lag_s), so the result lies in one unambiguous interval.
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
    x = np.where(valid, (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12), 0.0)
    y = np.where(valid, (y - np.nanmean(y)) / (np.nanstd(y) + 1e-12), 0.0)
    rate = _dominant_rate_hz(np.where(valid, fm, np.nan), fs)
    limit = float(max_lag_s)
    if np.isfinite(rate) and rate > 0:
        limit = min(limit, 0.5 / rate)
    kmax = max(1, int(np.floor(limit * fs)))
    best_k, best_c = 0, -np.inf
    for k in range(-kmax, kmax + 1):
        if k >= 0:
            c = np.sum(x[:n - k] * y[k:])
        else:
            c = np.sum(x[-k:] * y[:n + k])
        if c > best_c:
            best_c, best_k = c, k
    return float(best_k / fs)


def _coupling_metrics(fm: np.ndarray, am: np.ndarray, fs: float, max_lag_s: float) -> Tuple[float, float, float]:
    return (
        _safe_corr(fm, am),
        am_lag_after_fm_s(fm, am, fs=fs, max_lag_s=max_lag_s),
        _phase_locking_value(fm, am),
    )


def analyze_source_filter_amfm(
    audio_signal: np.ndarray,
    sr: float,
    times: np.ndarray,
    f0_hz: np.ndarray,
    fm_component_cents: np.ndarray,
    options: Optional[Dict[str, Any]] = None,
) -> SourceFilterAMFMResult:
    opts = dict(SOURCE_FILTER_AMFM_DEFAULTS)
    if options:
        opts.update(options)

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
        "Observed AM is not automatically active amplitude vibrato; part of it may be predicted by harmonic-resonance interaction.",
    ]

    frame_times, harmonics, harmonic_freqs, harmonic_amps_db = _track_harmonic_amplitudes(
        audio_signal=audio_signal,
        sr=sr,
        target_times=times,
        f0_hz=f0_hz,
        options=opts,
    )

    f0_frames = _interp_to_times(times, f0_hz, frame_times)
    fm_frames = _interp_to_times(times, fm, frame_times)

    harmonic_centered = _center_harmonic_tracks(harmonic_amps_db)
    observed_am = _aggregate_harmonic_am(harmonic_centered)

    common_mode_am, harmonic_specific_am, common_mode_sd, harmonic_specific_sd, harmonic_specific_fraction = (
        _common_and_harmonic_specific_am(harmonic_centered)
    )

    harmonic_specific_rms = _harmonic_specific_rms_series(harmonic_specific_am)

    harmonic_predicted, envelope_freqs, envelope_db = _predict_filter_am_from_harmonics(
        frame_times=frame_times,
        f0_frames=f0_frames,
        harmonic_numbers=harmonics,
        harmonic_freqs=harmonic_freqs,
        harmonic_amps_db=harmonic_amps_db,
        options=opts,
    )
    predicted_am = _aggregate_harmonic_am(harmonic_predicted)

    harmonic_residual = harmonic_centered - harmonic_predicted
    residual_am = observed_am - predicted_am

    fs_track = _safe_sampling_rate(frame_times)
    if not np.isfinite(fs_track):
        fs_track = 1.0 / max(float(opts.get("step_ms", 5.0)) / 1000.0, 1e-6)

    low = float(opts.get("bandpass_low_hz", 2.0))
    high = float(opts.get("bandpass_high_hz", 15.0))
    order = int(opts.get("bandpass_order", 4))

    observed_comp = _bandpass(observed_am, fs_track, low, high, order)
    predicted_comp = _bandpass(predicted_am, fs_track, low, high, order)
    residual_comp = _bandpass(residual_am, fs_track, low, high, order)
    fm_comp = _bandpass(fm_frames, fs_track, low, high, order)

    common_mode_comp = _bandpass(common_mode_am, fs_track, low, high, order)
    harmonic_specific_rms_comp = _bandpass(harmonic_specific_rms, fs_track, low, high, order)

    lag_search = float(opts.get("lag_search_s", 0.25))
    obs_r, obs_lag, obs_plv = _coupling_metrics(fm_comp, observed_comp, fs_track, lag_search)
    pred_r, pred_lag, pred_plv = _coupling_metrics(fm_comp, predicted_comp, fs_track, lag_search)
    res_r, res_lag, res_plv = _coupling_metrics(fm_comp, residual_comp, fs_track, lag_search)

    obs_sd = _safe_std(observed_comp)
    pred_sd = _safe_std(predicted_comp)
    res_sd = _safe_std(residual_comp)

    if np.isfinite(obs_sd) and obs_sd > 1e-12 and np.isfinite(pred_sd):
        predicted_fraction = float(np.clip((pred_sd ** 2) / (obs_sd ** 2), 0.0, 5.0))
    else:
        predicted_fraction = np.nan

    valid_harm_count = np.sum(np.any(np.isfinite(harmonic_amps_db), axis=0)) if harmonic_amps_db.size else 0
    min_h = int(opts.get("min_valid_harmonics", 3))
    if valid_harm_count < min_h:
        reliability = "low"
        notes.append("Too few valid harmonics were tracked for a robust source-filter estimate.")
    elif valid_harm_count < min_h + 3:
        reliability = "moderate"
    else:
        reliability = "experimental_good"

    # ------------------------------------------------------------------
    # Interpretation logic
    # ------------------------------------------------------------------
    # The slope-based predicted AM is exported, but the classification uses
    # a more robust experimental decomposition:
    # - low observed AM -> low_am_or_undetermined
    # - high harmonic-specific fraction with low/moderate common-mode AM -> mostly filter-like
    # - meaningful common-mode AM plus meaningful harmonic-specific AM -> mixed
    # - strong common-mode AM with low harmonic-specific fraction -> mostly residual/source-like
    #
    # This avoids treating the slope prediction as the only evidence for
    # source-filter AM, because it can underestimate filter-driven AM when
    # harmonic tracking/STFT resolution is imperfect.
    if np.isfinite(obs_sd) and obs_sd < 0.25:
        label = "low_am_or_undetermined"
        classification_basis = "observed_am_below_threshold"
    elif np.isfinite(harmonic_specific_fraction):
        if harmonic_specific_fraction >= 0.55 and (not np.isfinite(common_mode_sd) or common_mode_sd < 0.65):
            label = "mostly_filter_predicted_am"
            classification_basis = "high_harmonic_specific_fraction_low_common_mode"
        elif harmonic_specific_fraction >= 0.25 and np.isfinite(common_mode_sd) and common_mode_sd >= 0.65:
            label = "mixed_filter_and_residual_am"
            classification_basis = "common_mode_plus_harmonic_specific_am"
        elif harmonic_specific_fraction >= 0.45:
            label = "mixed_filter_and_residual_am"
            classification_basis = "moderate_harmonic_specific_fraction"
        else:
            label = "mostly_residual_or_unexplained_am"
            classification_basis = "dominant_common_mode_or_residual_am"
    elif np.isfinite(predicted_fraction):
        if predicted_fraction >= 0.65:
            label = "mostly_filter_predicted_am"
        elif predicted_fraction >= 0.25:
            label = "mixed_filter_and_residual_am"
        else:
            label = "mostly_residual_or_unexplained_am"
        classification_basis = "slope_predicted_fraction_fallback"
    else:
        label = "undetermined"
        classification_basis = "insufficient_evidence"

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
        notes=notes,
    )


def analyze_source_filter_amfm_from_dynamics(
    dynamics_result: Any,
    audio_signal: np.ndarray,
    sr: float,
    options: Optional[Dict[str, Any]] = None,
) -> SourceFilterAMFMResult:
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


def plot_source_filter_amfm_panel(
    result: SourceFilterAMFMResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> Optional[str]:
    if plt is None or GridSpec is None:
        return save_path

    fig = plt.figure(figsize=(15.5, 10.5), facecolor="#07111f")
    gs = GridSpec(2, 2, figure=fig, left=0.06, right=0.96, top=0.88, bottom=0.08, wspace=0.25, hspace=0.34)
    fig.text(0.5, 0.955, "Experimental Source-filter AM/FM Analysis", ha="center", va="top", fontsize=20, fontweight="bold", color="#edf4ff")
    if filename:
        fig.text(0.5, 0.925, str(filename), ha="center", va="top", fontsize=10.5, color="#9fb5d6")
    fig.text(0.035, 0.965, "∿  VibratoScope", ha="left", va="top", fontsize=12.5, fontweight="bold", color="#dbeafe")

    def style(ax, title, xlabel=None, ylabel=None):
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

    ax1 = fig.add_subplot(gs[0, 0])
    style(ax1, "FM and AM components", "Time (s)", "Component")
    if result.times_s.size:
        ax1.plot(result.times_s, result.fm_component_cents, color="#38d8ff", linewidth=1.5, label="FM component (cents)")
        ax1.plot(result.times_s, result.observed_am_component_db, color="#ffb703", linewidth=1.5, label="Observed AM (dB)")
        ax1.plot(result.times_s, result.predicted_filter_am_component_db, color="#35d64f", linewidth=1.5, label="Predicted filter AM (dB)")
        ax1.plot(result.times_s, result.residual_am_component_db, color="#ff4d45", linewidth=1.5, label="Residual AM (dB)")
        leg = ax1.legend(fontsize=8, loc="best")
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color("#edf4ff")

    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2, "Observed vs predicted AM", "Observed AM component (dB)", "Predicted filter AM component (dB)")
    valid = np.isfinite(result.observed_am_component_db) & np.isfinite(result.predicted_filter_am_component_db)
    if np.sum(valid) >= 3:
        ax2.scatter(result.observed_am_component_db[valid], result.predicted_filter_am_component_db[valid], s=22, alpha=0.75, color="#38d8ff", edgecolors="white", linewidths=0.3)
        ax2.text(0.05, 0.94, f"r = {result.predicted_fm_am_r:.3f}" if np.isfinite(result.predicted_fm_am_r) else "r = N/A", transform=ax2.transAxes, ha="left", va="top", color="#edf4ff")

    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3, "Harmonic amplitude tracks", "Time (s)", "Centered amplitude (dB)")
    if result.harmonic_amps_db.size:
        centered = _center_harmonic_tracks(result.harmonic_amps_db)
        max_plot = min(8, centered.shape[1])
        for j in range(max_plot):
            ax3.plot(result.times_s, centered[:, j], linewidth=1.0, alpha=0.75, label=f"H{j+1}")
        leg = ax3.legend(fontsize=7, loc="best", ncol=2)
        if leg:
            leg.get_frame().set_facecolor("#0d1d31")
            leg.get_frame().set_edgecolor("#3a638d")
            for txt in leg.get_texts():
                txt.set_color("#edf4ff")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#0a1728")
    ax4.axis("off")
    lines = [
        f"Interpretation: {result.interpretation_label}",
        f"Reliability: {result.reliability_label}",
        f"Basis: {getattr(result, 'classification_basis', 'not_available')}",
        "",
        f"Observed AM SD: {_format_value(result.observed_am_sd_db)} dB",
        f"Predicted filter AM SD: {_format_value(result.predicted_am_sd_db)} dB",
        f"Residual AM SD: {_format_value(result.residual_am_sd_db)} dB",
        f"Predicted variance fraction: {_format_value(result.predicted_fraction_of_observed_variance, '.3f')}",
        "",
        f"Common-mode AM SD: {_format_value(getattr(result, 'common_mode_am_sd_db', np.nan))} dB",
        f"Harmonic-specific AM SD: {_format_value(getattr(result, 'harmonic_specific_am_sd_db', np.nan))} dB",
        f"Harmonic-specific fraction: {_format_value(getattr(result, 'harmonic_specific_fraction', np.nan), '.3f')}",
        "",
        f"Observed FM-AM r: {_format_value(result.observed_fm_am_r, '.3f')}",
        f"Observed FM-AM PLV: {_format_value(result.observed_fm_am_plv, '.3f')}",
        f"Residual FM-AM r: {_format_value(result.residual_fm_am_r, '.3f')}",
        f"Residual FM-AM PLV: {_format_value(result.residual_fm_am_plv, '.3f')}",
        "",
        "Caution: experimental descriptor, not proof of active amplitude vibrato.",
    ]
    y = 0.95
    for line in lines:
        ax4.text(0.04, y, line, transform=ax4.transAxes, ha="left", va="top", fontsize=10, color="#edf4ff")
        y -= 0.06 if line else 0.035

    fig.text(
        0.06,
        0.025,
        "Caution: experimental research descriptor. This figure does not prove active amplitude vibrato; "
        "observed AM may reflect source-filter interaction, recording conditions, or harmonic-resonance effects.",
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
