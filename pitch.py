# pitch.py

import os
import numpy as np
import pandas as pd
import librosa
import parselmouth
from scipy import fft
from sfeeds import extract_pitch_sfeeds, measure_harmonic

try:
    import pyreaper
    PYREAPER_AVAILABLE = True
except ImportError:
    pyreaper = None
    PYREAPER_AVAILABLE = False


########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    """
    Convert input to a 1-D float numpy array.
    """
    return np.asarray(x, dtype=float).ravel()


def _sanitize_pitch_track(freqs, fmin=None, fmax=None):
    """
    Replace invalid pitch values with NaN and optionally enforce a frequency range.
    """
    freqs = _as_float_array(freqs)

    invalid = ~np.isfinite(freqs) | (freqs <= 0)
    freqs[invalid] = np.nan

    if fmin is not None:
        freqs[freqs < float(fmin)] = np.nan
    if fmax is not None:
        freqs[freqs > float(fmax)] = np.nan

    return freqs


def _save_pitch_txt(file_path, suffix, times, freqs):
    """
    Save pitch contour as a tab-delimited text file next to the source WAV.
    """
    if file_path is None:
        return None

    out_txt = os.path.splitext(file_path)[0] + suffix
    df = pd.DataFrame({
        "time_s": _as_float_array(times),
        "f0_Hz": _as_float_array(freqs)
    })
    df.to_csv(out_txt, sep="\t", index=False, header=["time_s", "f0_Hz"])
    return out_txt


########################################
# LOAD AUDIO
########################################

def load_audio(file_path, sr=22050):
    """
    Load audio as mono.

    Parameters
    ----------
    file_path : str
        Path to audio file.
    sr : int or None
        Target sampling rate. If None, preserves original rate.

    Returns
    -------
    y : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    """
    y, sr = librosa.load(file_path, sr=sr, mono=True)
    return _as_float_array(y), int(sr)


########################################
# PITCH EXTRACTION FUNCTIONS
########################################

def extract_pitch_with_praat(
    wav_path,
    fmin=50.0,
    fmax=1500.0,
    time_step=0.005,
    save_txt=True,
):
    """
    Extract pitch using Praat autocorrelation via Parselmouth.

    Parameters
    ----------
    wav_path : str
        Path to WAV file.
    fmin : float
        Pitch floor in Hz.
    fmax : float
        Pitch ceiling in Hz.
    time_step : float
        Time step in seconds.
    save_txt : bool
        If True, save the extracted contour beside the WAV file.

    Returns
    -------
    times : np.ndarray
    freqs : np.ndarray
    """
    snd = parselmouth.Sound(wav_path)
    pitch_obj = snd.to_pitch_ac(
        time_step=time_step,
        pitch_floor=fmin,
        pitch_ceiling=fmax
    )

    times = _as_float_array(pitch_obj.xs())
    freqs = _sanitize_pitch_track(pitch_obj.selected_array["frequency"], fmin=fmin, fmax=fmax)

    if save_txt:
        _save_pitch_txt(wav_path, "_pitch_praat.txt", times, freqs)
    return times, freqs


def extract_pitch_with_praat_adaptive(
    wav_path,
    fmin=50.0,
    fmax=1500.0,
    time_step=0.005,
    floor_factor=0.75,
    min_valid_points=20,
    return_info=False,
):
    """Two-pass Praat extraction with a conservative adaptive pitch floor.

    The first pass uses the supplied pitch floor. A second pass is then run
    with ``floor_factor * preliminary_median_f0`` when enough valid points are
    available. The adaptive floor is never lower than the user/default floor
    and is kept safely below the pitch ceiling.

    This shortens Praat's autocorrelation window for sustained notes and
    reduces temporal averaging of fast F0 modulation. If the second pass
    yields too few valid frames, the first-pass contour is retained.

    Research Mode can continue to call :func:`extract_pitch_with_praat`
    directly when a manually selected fixed floor is required.
    """
    fmin = float(fmin)
    fmax = float(fmax)
    floor_factor = float(floor_factor)
    min_valid_points = int(max(3, min_valid_points))

    times_first, freqs_first = extract_pitch_with_praat(
        wav_path,
        fmin=fmin,
        fmax=fmax,
        time_step=time_step,
        save_txt=False,
    )

    valid_first = freqs_first[np.isfinite(freqs_first) & (freqs_first > 0)]
    preliminary_median = float(np.nanmedian(valid_first)) if valid_first.size else np.nan
    info = {
        "adaptive_used": False,
        "preliminary_floor_hz": fmin,
        "final_floor_hz": fmin,
        "preliminary_median_f0_hz": preliminary_median,
    }

    if valid_first.size < min_valid_points or not (0.0 < floor_factor < 1.0):
        _save_pitch_txt(wav_path, "_pitch_praat.txt", times_first, freqs_first)
        return (times_first, freqs_first, info) if return_info else (times_first, freqs_first)

    adaptive_floor = max(fmin, floor_factor * preliminary_median)
    adaptive_floor = min(adaptive_floor, 0.90 * fmax)

    if not np.isfinite(adaptive_floor) or adaptive_floor <= fmin * 1.01:
        _save_pitch_txt(wav_path, "_pitch_praat.txt", times_first, freqs_first)
        return (times_first, freqs_first, info) if return_info else (times_first, freqs_first)

    try:
        times_second, freqs_second = extract_pitch_with_praat(
            wav_path,
            fmin=adaptive_floor,
            fmax=fmax,
            time_step=time_step,
            save_txt=False,
        )
        valid_second = int(np.sum(np.isfinite(freqs_second) & (freqs_second > 0)))
        required_second = max(min_valid_points, int(np.ceil(0.50 * valid_first.size)))

        if valid_second >= required_second:
            info["adaptive_used"] = True
            info["final_floor_hz"] = float(adaptive_floor)
            _save_pitch_txt(wav_path, "_pitch_praat.txt", times_second, freqs_second)
            return (times_second, freqs_second, info) if return_info else (times_second, freqs_second)
    except Exception:
        pass

    _save_pitch_txt(wav_path, "_pitch_praat.txt", times_first, freqs_first)
    return (times_first, freqs_first, info) if return_info else (times_first, freqs_first)


########################################
# OCTAVE GUARD (VibratoScope 2.1.1, C25; SFEEDS since 2.2.1, C26)
########################################

OCTAVE_GUARD_MAX_DEVIATION_CENTS = 400.0
OCTAVE_GUARD_MAX_OFF_FRACTION = 0.02
OCTAVE_GUARD_FLOOR_FACTOR = 0.75
OCTAVE_GUARD_CEILING_FACTOR = 1.5
OCTAVE_GUARD_MIN_ANCHOR_FRAMES = 10

LAST_OCTAVE_GUARD_INFO = {}


def _empty_octave_guard_info(fmin, fmax):
    return {
        "enabled": False,
        "applied": False,
        "status": "not_checked",
        "anchor_available": False,
        "anchor_median_f0_hz": np.nan,
        "off_fraction_first_pass": np.nan,
        "off_fraction_final": np.nan,
        "search_floor_hz": float(fmin),
        "search_ceiling_hz": float(fmax),
    }


def estimate_f0_anchor(audio_data, sr, fmin=50.0, fmax=1500.0, time_step=0.010, median_window_s=0.25):
    """Coarse F0 contour used only to detect octave errors of a tracker.

    The contour is the Praat autocorrelation pitch (Boersma, 1993) of the
    same samples, with the supplied floor and ceiling and Praat's path
    finder. Frames more than 400 cents from the running median of 0.25 s
    are removed, so that isolated octave jumps of the reference do not
    count. With a low floor the Praat window is long and smooths the
    vibrato, so this contour is not used for any measurement. It is used
    for the octave only.

    Returns
    -------
    times : np.ndarray
        Frame centres in seconds.
    f0 : np.ndarray
        Coarse F0 in Hz, NaN in unvoiced or removed frames.
    """
    y = _as_float_array(audio_data)
    y = np.where(np.isfinite(y), y, 0.0)
    empty = np.asarray([], dtype=float)
    if y.size < 16 or not (0.0 < float(fmin) < float(fmax)):
        return empty, empty
    ceiling = float(min(float(fmax), 0.49 * float(sr)))
    snd = parselmouth.Sound(y, sampling_frequency=float(sr))
    pitch_obj = snd.to_pitch_ac(time_step=float(time_step), pitch_floor=float(fmin), pitch_ceiling=ceiling)
    times = _as_float_array(pitch_obj.xs())
    f0 = _sanitize_pitch_track(pitch_obj.selected_array["frequency"], fmin=fmin, fmax=fmax)

    half = int(max(1, round(0.5 * float(median_window_s) / float(time_step))))
    if f0.size > 2 * half and np.any(np.isfinite(f0)):
        padded = np.pad(f0, half, mode="constant", constant_values=np.nan)
        stacked = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", category=RuntimeWarning)
            running_median = np.nanmedian(stacked, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            deviation = 1200.0 * np.abs(np.log2(f0 / running_median))
        f0 = np.where(deviation <= OCTAVE_GUARD_MAX_DEVIATION_CENTS, f0, np.nan)
    return times, f0


def _octave_guard_range(anchor_f0, fmin, fmax):
    """Search range that contains the reference contour and no octave error.

    A tracker that locks to a harmonic or a subharmonic returns a simple
    ratio of F0. The nearest ones are 3/4 and 2/3 below and 3/2 and 2
    above. With ``low`` and ``high`` the extremes of the reference contour,
    the floor is the geometric mean of ``low`` and ``0.75 * high`` and the
    ceiling is the geometric mean of ``high`` and ``1.5 * low``. For a
    sustained note this is about 250 cents below and 350 cents above the
    contour. If the contour spans more than a fourth (floor) or a fifth
    (ceiling), no such gap exists and ``0.75 * low`` or ``1.5 * high`` is
    used. The range never exceeds the supplied one.
    """
    good = np.isfinite(anchor_f0) & (anchor_f0 > 0)
    low = float(np.min(anchor_f0[good]))
    high = float(np.max(anchor_f0[good]))
    if OCTAVE_GUARD_FLOOR_FACTOR * high < low:
        floor = float(np.sqrt(low * OCTAVE_GUARD_FLOOR_FACTOR * high))
    else:
        floor = OCTAVE_GUARD_FLOOR_FACTOR * low
    if high < OCTAVE_GUARD_CEILING_FACTOR * low:
        ceiling = float(np.sqrt(high * OCTAVE_GUARD_CEILING_FACTOR * low))
    else:
        ceiling = OCTAVE_GUARD_CEILING_FACTOR * high
    return max(float(fmin), floor), min(float(fmax), ceiling)


def _octave_off_fraction(times, f0, anchor_times, anchor_f0, max_deviation_cents=OCTAVE_GUARD_MAX_DEVIATION_CENTS):
    """Fraction of voiced tracker frames further than the limit from the anchor."""
    times = _as_float_array(times)
    f0 = _as_float_array(f0)
    good_anchor = np.isfinite(anchor_f0) & (anchor_f0 > 0)
    valid = np.isfinite(f0) & (f0 > 0)
    if np.sum(good_anchor) < OCTAVE_GUARD_MIN_ANCHOR_FRAMES or not np.any(valid):
        return np.nan
    reference = np.interp(times[valid], anchor_times[good_anchor], np.log2(anchor_f0[good_anchor]))
    deviation = 1200.0 * np.abs(np.log2(f0[valid]) - reference)
    return float(np.mean(deviation > float(max_deviation_cents)))


def _run_with_octave_guard(extract, audio_data, sr, fmin, fmax, enabled=True, correct=None):
    """Run ``extract(fmin, fmax)`` and repeat it in a narrower range if needed.

    ``extract`` returns ``(times, f0, details)``. The first pass uses the
    range supplied by the user. If more than 2 % of its voiced frames lie
    more than 400 cents from the coarse Praat contour of
    :func:`estimate_f0_anchor`, the tracker is run again in the range of
    :func:`_octave_guard_range`. The second pass is kept when it has
    at least half as many voiced frames as the first and fewer frames away
    from the reference. Contours that agree with the reference are returned
    unchanged from the first pass.

    ``correct(first, anchor_times, anchor_f0)``, when given, supplies the second
    contour from the first one and the search range is not changed (SFEEDS).

    ``info["status"]`` is ``disabled``, ``no_reference`` (too few voiced
    reference frames), ``agrees`` (first pass kept), ``corrected`` (second
    pass kept and within the 2 % limit) or ``unresolved`` (the returned
    contour still has more than 2 % of its frames away from the reference).
    """
    fmin = float(fmin)
    fmax = float(fmax)
    info = _empty_octave_guard_info(fmin, fmax)
    info["enabled"] = bool(enabled)
    first = extract(fmin, fmax)
    if not enabled:
        info["status"] = "disabled"
        return first, info

    info["status"] = "no_reference"
    try:
        anchor_times, anchor_f0 = estimate_f0_anchor(audio_data, sr, fmin=fmin, fmax=fmax)
    except Exception:
        return first, info
    good = np.isfinite(anchor_f0) & (anchor_f0 > 0)
    if int(np.sum(good)) < OCTAVE_GUARD_MIN_ANCHOR_FRAMES:
        return first, info

    off_first = _octave_off_fraction(first[0], first[1], anchor_times, anchor_f0)
    if not np.isfinite(off_first):
        return first, info
    info["anchor_available"] = True
    info["anchor_median_f0_hz"] = float(np.median(anchor_f0[good]))
    info["off_fraction_first_pass"] = off_first
    info["off_fraction_final"] = off_first
    if off_first <= OCTAVE_GUARD_MAX_OFF_FRACTION:
        info["status"] = "agrees"
        return first, info

    info["status"] = "unresolved"
    if correct is not None:
        floor, ceiling = fmin, fmax
    else:
        floor, ceiling = _octave_guard_range(anchor_f0, fmin, fmax)
        if not (floor < ceiling) or (floor <= fmin * 1.01 and ceiling >= fmax * 0.99):
            return first, info

    try:
        second = extract(floor, ceiling) if correct is None else correct(first, anchor_times, anchor_f0)
    except Exception:
        return first, info
    valid_first = int(np.sum(np.isfinite(first[1]) & (first[1] > 0)))
    valid_second = int(np.sum(np.isfinite(second[1]) & (second[1] > 0)))
    off_second = _octave_off_fraction(second[0], second[1], anchor_times, anchor_f0)
    if (
        valid_second >= max(3, int(np.ceil(0.5 * valid_first)))
        and np.isfinite(off_second)
        and off_second < off_first
    ):
        info["applied"] = True
        info["off_fraction_final"] = off_second
        info["search_floor_hz"] = float(floor)
        info["search_ceiling_hz"] = float(ceiling)
        if off_second <= OCTAVE_GUARD_MAX_OFF_FRACTION:
            info["status"] = "corrected"
        return second, info
    return first, info


LAST_PYIN_INFO = {}


def _qifft_offset(mag, k):
    """Fractional bin offset of a spectral peak (quadratic fit to log magnitude).

    Quadratically interpolated FFT peak estimation (Smith and Serra, 1987;
    Smith, Spectral Audio Signal Processing, 2011). Returns 0 at the spectrum
    edges or when the three log magnitudes do not form a maximum.
    """
    mag = np.asarray(mag, dtype=float)
    if k <= 0 or k >= mag.size - 1:
        return 0.0
    eps = np.finfo(float).tiny
    a, b, c = np.log(np.maximum(mag[k - 1:k + 2], eps))
    denom = a - 2.0 * b + c
    if not np.isfinite(denom) or denom >= 0:
        return 0.0
    p = 0.5 * (a - c) / denom
    return float(np.clip(p, -0.5, 0.5))


def _parabolic_offset(values, k):
    """Fractional offset of a maximum from a parabola through three samples."""
    v = np.asarray(values, dtype=float)
    if k <= 0 or k >= v.size - 1:
        return 0.0
    a, b, c = v[k - 1:k + 2]
    denom = a - 2.0 * b + c
    if not np.isfinite(denom) or denom >= 0:
        return 0.0
    return float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))


def _pyin_frame_length(sr, fmin, minimum=512):
    """Smallest power-of-two frame holding two periods of ``fmin``."""
    need = 2.0 * float(sr) / max(float(fmin), 1e-6)
    return int(max(minimum, 2 ** int(np.ceil(np.log2(need)))))


def extract_pitch_with_yin(
    audio_data,
    sr,
    fmin=50.0,
    fmax=1500.0,
    file_path=None,
    time_step=0.005,
    frame_length=None,
    adaptive=True,
    octave_guard=True,
):
    """
    Extract pitch using librosa.pyin.

    Parameters
    ----------
    audio_data : np.ndarray
        Audio waveform.
    sr : int
        Sampling rate.
    fmin : float
        Minimum F0 in Hz.
    fmax : float
        Maximum F0 in Hz.
    file_path : str or None
        If provided, saves a TXT file alongside the source file.
    time_step : float
        Desired time step in seconds.
    frame_length : int or None
        Analysis frame length in samples. ``None`` (default since 2.1.0)
        selects it automatically (see Notes); an integer reproduces a fixed
        frame (2.0.x used 2048 samples).
    adaptive : bool
        With ``frame_length=None``, run a preliminary pass and raise the
        search floor to 0.75 x the preliminary median F0 before choosing the
        frame, as for the adaptive Praat floor.
    octave_guard : bool
        Compare the contour with the coarse Praat contour of
        :func:`estimate_f0_anchor` and, if more than 2 % of the voiced
        frames are more than 400 cents away, repeat the extraction in a
        range bounded by that contour (see :func:`_run_with_octave_guard`).
        ``False`` reproduces the contour of the first pass. The outcome is
        stored in ``LAST_OCTAVE_GUARD_INFO``.

    Notes
    -----
    pYIN averages the difference function over the analysis frame, so the
    frame acts as a low-pass filter on the F0 contour. The 2.0.x frame of
    2048 samples (93 ms at 22.05 kHz) reduced the measured extent of a
    5.5 Hz, 50-cent sinusoidal vibrato to about 33 cents (-33 %) and of a
    6.5 Hz, 100-cent vibrato to about 55 cents (-45 %) in the 2.1.0 audit.
    The frame is now the smallest power of two holding two periods of the
    search floor (minimum 512 samples). With a 50 Hz floor the frame is
    1024 samples at 22.05 kHz (about -9 % on the same signals); with the
    adaptive floor for a 220 Hz voice it is 512 samples (about -2 %).

    Returns
    -------
    times : np.ndarray
    f0 : np.ndarray
    """
    audio_data = _as_float_array(audio_data)
    hop_length = max(1, int(round(time_step * sr)))
    requested_frame_length = frame_length

    def _extract(search_fmin, search_fmax):
        fmin_used = float(search_fmin)
        preliminary_median = np.nan
        frame = requested_frame_length
        if frame is None:
            if adaptive:
                f0_pre, _, _ = librosa.pyin(
                    audio_data, sr=sr, fmin=float(search_fmin), fmax=float(search_fmax),
                    frame_length=_pyin_frame_length(sr, search_fmin, minimum=2048),
                    hop_length=hop_length,
                )
                f0_pre = _sanitize_pitch_track(f0_pre, fmin=search_fmin, fmax=search_fmax)
                if np.any(np.isfinite(f0_pre)):
                    preliminary_median = float(np.nanmedian(f0_pre))
                    fmin_used = float(min(
                        max(float(search_fmin), 0.75 * preliminary_median),
                        float(search_fmax) / 2.0,
                    ))
                    fmin_used = max(fmin_used, float(search_fmin))
            frame = _pyin_frame_length(sr, fmin_used)

        f0_pass, _, _ = librosa.pyin(
            audio_data,
            sr=sr,
            fmin=fmin_used,
            fmax=float(search_fmax),
            frame_length=int(frame),
            hop_length=hop_length
        )
        f0_pass = _sanitize_pitch_track(f0_pass, fmin=fmin, fmax=fmax)
        times_pass = librosa.times_like(f0_pass, sr=sr, hop_length=hop_length)
        details = {
            "frame_length_samples": int(frame),
            "frame_length_s": float(frame) / float(sr),
            "fmin_used_hz": fmin_used,
            "fmax_used_hz": float(search_fmax),
            "preliminary_median_f0_hz": preliminary_median,
        }
        return _as_float_array(times_pass), f0_pass, details

    (times, f0, details), guard_info = _run_with_octave_guard(
        _extract, audio_data, sr, fmin, fmax, enabled=bool(octave_guard)
    )

    LAST_PYIN_INFO.clear()
    LAST_PYIN_INFO.update(details)
    LAST_OCTAVE_GUARD_INFO.clear()
    LAST_OCTAVE_GUARD_INFO.update(guard_info, tracker="yin")

    _save_pitch_txt(file_path, "_pitch_yin.txt", times, f0)
    return _as_float_array(times), f0


def extract_pitch_with_hps(
    audio_data,
    sr,
    file_path,
    fmin=50.0,
    fmax=1500.0,
    frame_length=0.04,
    hop_length=0.01,
    num_harmonics=5
):
    """
    Extract pitch using Harmonic Product Spectrum (HPS) with harmonic correction.

    Parameters
    ----------
    audio_data : np.ndarray
        Audio waveform.
    sr : int
        Sampling rate.
    file_path : str
        Source WAV path for TXT export.
    fmin : float
        Minimum F0 in Hz.
    fmax : float
        Maximum F0 in Hz.
    frame_length : float
        Frame length in seconds.
    hop_length : float
        Hop length in seconds.
    num_harmonics : int
        Number of harmonics used in HPS multiplication.

    Returns
    -------
    times : np.ndarray
    f0 : np.ndarray
    """
    audio_data = _as_float_array(audio_data)

    frame_samples = max(16, int(round(frame_length * sr)))
    hop_samples = max(1, int(round(hop_length * sr)))

    if len(audio_data) < frame_samples:
        n_frames = 1
    else:
        n_frames = int(np.floor((len(audio_data) - frame_samples) / hop_samples)) + 1
        n_frames = max(n_frames, 1)

    f0 = np.full(n_frames, np.nan, dtype=float)
    times = np.full(n_frames, np.nan, dtype=float)

    for i in range(n_frames):
        start = i * hop_samples
        end = start + frame_samples
        frame = audio_data[start:end]

        if len(frame) < frame_samples:
            frame = np.pad(frame, (0, frame_samples - len(frame)), mode="constant")

        center_time = (start + frame_samples / 2.0) / sr
        times[i] = center_time

        if not np.any(np.isfinite(frame)) or np.max(np.abs(frame)) == 0:
            continue

        window = np.hanning(frame_samples)
        frame_windowed = frame * window

        N = int(frame_samples * 4)
        spectrum = np.abs(fft.rfft(frame_windowed, n=N))
        freqs = fft.rfftfreq(N, d=1.0 / sr)

        if len(freqs) == 0 or len(spectrum) == 0:
            continue

        # Correct HPS alignment: candidate bin k is multiplied by the
        # magnitudes at k, 2k, 3k, ... .  The previous interpolation mapped
        # the decimated spectra back onto their original frequencies and
        # effectively multiplied nearly the same bin repeatedly.
        n_harm = max(1, int(num_harmonics))
        max_hps_len = len(spectrum) // n_harm
        if max_hps_len < 2:
            continue

        eps = np.finfo(float).tiny
        hps_log = np.log(np.maximum(spectrum[:max_hps_len], eps))
        for h in range(2, n_harm + 1):
            harmonic_slice = spectrum[::h][:max_hps_len]
            hps_log += np.log(np.maximum(harmonic_slice, eps))

        hps_freqs = freqs[:max_hps_len]
        valid = (hps_freqs >= fmin) & (hps_freqs <= fmax)
        if not np.any(valid):
            continue

        valid_idx = np.flatnonzero(valid)
        k_peak = int(valid_idx[np.argmax(hps_log[valid])])
        bin_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
        # 2.1.0: sub-bin refinement. Without it the estimate is quantized to
        # the zero-padded bin (6.25 Hz for a 40 ms frame), about 49 cents
        # at 220 Hz, which is comparable to a vibrato half-extent.
        peak_freq = float(freqs[k_peak] + _parabolic_offset(hps_log, k_peak) * bin_hz)

        # Harmonic correction: prefer a lower subharmonic if supported by the original spectrum
        for h in range(int(num_harmonics), 1, -1):
            possible_f0 = peak_freq / h
            if fmin <= possible_f0 <= fmax:
                idx = np.argmin(np.abs(freqs - possible_f0))
                if 0 <= idx < len(spectrum) and spectrum[idx] > 0.1 * np.nanmax(spectrum):
                    lo, hi = max(1, idx - 1), min(len(spectrum) - 2, idx + 1)
                    k_sub = lo + int(np.argmax(spectrum[lo:hi + 1]))
                    peak_freq = float(freqs[k_sub] + _qifft_offset(spectrum, k_sub) * bin_hz)
                    break

        if fmin <= peak_freq <= fmax:
            f0[i] = peak_freq

    f0 = _sanitize_pitch_track(f0, fmin=fmin, fmax=fmax)
    _save_pitch_txt(file_path, "_pitch_hps.txt", times, f0)
    return times, f0


def extract_pitch_with_reaper(audio_data, sr, fmin=50.0, fmax=1500.0, file_path=None, octave_guard=True):
    """
    Extract pitch using REAPER (pyreaper wrapper).

    This method is optional. If pyreaper is not installed, a clear error is raised
    only when the REAPER method is explicitly requested.

    With ``octave_guard=True`` the contour is compared with the coarse
    Praat contour of :func:`estimate_f0_anchor`. If more than 2 %
    of the voiced frames are more than 400 cents away, REAPER is run again
    in a range bounded by that contour (see :func:`_run_with_octave_guard`).
    ``False`` reproduces the contour of the first pass. The outcome is
    stored in ``LAST_OCTAVE_GUARD_INFO``.
    """
    if not PYREAPER_AVAILABLE:
        raise ImportError(
            "REAPER support is optional and requires pyreaper. "
            "Install pyreaper to use the REAPER pitch extraction method."
        )

    audio_data = _as_float_array(audio_data)

    if audio_data.size == 0:
        raise ValueError("Invalid audio data.")
    if not np.any(np.isfinite(audio_data)):
        raise ValueError("Audio data contains no finite values.")

    max_abs = np.nanmax(np.abs(audio_data))
    if max_abs == 0:
        raise ValueError("Audio data is silent.")

    audio_data_int16 = np.int16(np.clip(audio_data / max_abs, -1.0, 1.0) * 32767)

    def _extract(search_fmin, search_fmax):
        try:
            reaper_output = pyreaper.reaper(
                audio_data_int16, sr, minf0=float(search_fmin), maxf0=float(search_fmax)
            )
        except Exception as e:
            print(f"REAPER pitch extraction failed: {str(e)}")
            raise

        if len(reaper_output) < 4:
            raise ValueError(f"Unexpected REAPER output format: got {len(reaper_output)} outputs")

        _, _, f0_times, f0_values = reaper_output[:4]
        return (
            _as_float_array(f0_times),
            _sanitize_pitch_track(f0_values, fmin=search_fmin, fmax=search_fmax),
            {},
        )

    (times, f0, _details), guard_info = _run_with_octave_guard(
        _extract, audio_data, sr, fmin, fmax, enabled=bool(octave_guard)
    )
    LAST_OCTAVE_GUARD_INFO.clear()
    LAST_OCTAVE_GUARD_INFO.update(guard_info, tracker="reaper")

    _save_pitch_txt(file_path, "_pitch_reaper.txt", times, f0)

    valid_count = np.sum(np.isfinite(f0))
    if len(f0) == 0 or valid_count < max(3, int(len(f0) * 0.1)):
        raise ValueError(f"Too few valid pitch points extracted by REAPER: {valid_count}/{len(f0)}")

    return times, f0


def _sfeeds_on_one_harmonic(audio_data, sr, times, f0, anchor_times, anchor_f0):
    """Turn an SFEEDS contour that follows harmonics into an F0 contour.

    The harmonic number of each frame is the nearest integer to its frequency
    divided by the reference contour. The most frequent number is kept. Frames
    on another harmonic are measured again at the kept one, so the contour does
    not change harmonic within a vibrato cycle, and the contour is divided by
    the kept number. All harmonics have the same rate and the same extent in
    cents, so both are measured on a strong partial, not on a fundamental that
    can be 20 dB weaker.

    Returns ``(f0, harmonic, n_measured_again)``.
    """
    voiced = np.flatnonzero(np.isfinite(f0) & (f0 > 0))
    good = np.isfinite(anchor_f0) & (anchor_f0 > 0)
    reference = 2.0 ** np.interp(times[voiced], anchor_times[good], np.log2(anchor_f0[good]))
    values = f0[voiced]
    number = np.maximum(1, np.rint(values / reference)).astype(int)

    def half_width(n):
        # Half the distance to the next harmonic, 200 cents at most
        return np.minimum(200.0, 600.0 * np.log2((n + 1.0) / n))

    on_harmonic = 1200.0 * np.abs(np.log2(values / (number * reference))) <= half_width(number)
    if not np.any(on_harmonic):
        return np.full_like(f0, np.nan), 0, 0
    harmonic = int(np.bincount(number[on_harmonic]).argmax())

    again = ~(on_harmonic & (number == harmonic))
    values = values.copy()
    values[again] = measure_harmonic(
        audio_data, sr, times[voiced][again], harmonic * reference[again], float(half_width(harmonic))
    )
    corrected = np.full_like(f0, np.nan)
    corrected[voiced] = values / harmonic
    return corrected, harmonic, int(np.sum(again))


def extract_pitch_with_sfeeds(
    audio_data, sr, fmin=50.0, fmax=700.0, time_step=0.0033, file_path=None, octave_guard=True, **kwargs
):
    """
    Extract pitch using SFEEDS (see ``sfeeds.py``).

    SFEEDS starts from the strongest spectral peak between 50 Hz and ``fmax``.
    When a formant makes a harmonic stronger than the fundamental, the tests
    of the method do not always return to F0, and the contour can lie on the
    second, third or sixth harmonic (2.2.1, C26).

    With ``octave_guard=True`` the contour is compared with the coarse Praat
    contour of :func:`estimate_f0_anchor`. If more than 2 % of the voiced
    frames are more than 400 cents away, the contour is corrected by
    :func:`_sfeeds_on_one_harmonic`. ``False`` returns the contour of the
    method itself. The outcome is stored in ``LAST_OCTAVE_GUARD_INFO``.

    The 100 ms frames of the method reduce the measured vibrato extent. The
    octave guard does not change that.
    """
    if isinstance(audio_data, str):
        audio_data = parselmouth.Sound(audio_data)
    if isinstance(audio_data, parselmouth.Sound):
        samples = np.mean(np.atleast_2d(audio_data.values), axis=0)
        sample_rate = float(audio_data.sampling_frequency)
    else:
        samples, sample_rate = audio_data, sr

    def _extract(search_fmin, search_fmax):
        times_pass, f0_pass = extract_pitch_sfeeds(
            audio_data, sr, fmin=search_fmin, fmax=search_fmax, time_step=time_step, file_path=None, **kwargs
        )
        return _as_float_array(times_pass), _as_float_array(f0_pass), {"harmonic": 1, "n_measured_again": 0}

    def _correct(first, anchor_times, anchor_f0):
        f0_corrected, harmonic, n_again = _sfeeds_on_one_harmonic(
            audio_data, sr, first[0], first[1], anchor_times, anchor_f0
        )
        return first[0], f0_corrected, {"harmonic": harmonic, "n_measured_again": n_again}

    (times, f0, details), guard_info = _run_with_octave_guard(
        _extract, samples, sample_rate, fmin, fmax, enabled=bool(octave_guard), correct=_correct
    )
    LAST_OCTAVE_GUARD_INFO.clear()
    LAST_OCTAVE_GUARD_INFO.update(guard_info, tracker="sfeeds", **details)

    if len(f0) > 0:
        _save_pitch_txt(file_path, "_pitch_sfeeds.txt", times, f0)
    return times, f0


########################################
# HARMONIC PITCH EXTRACTION
########################################

def extract_harmonic_pitch(y, sr, f0_est=None, candidate_harmonics=(2, 3, 4, 5), n_fft=4096, hop_length=None, search_bins=4, win_length=1024):
    """
    Extract a harmonic-based pitch contour from the STFT.

    This function is mainly used as a fallback when fundamental-based
    vibrato analysis does not produce enough valid cycles.

    Strategy
    --------
    1. If f0_est is available, test a small set of overtone candidates and
       select the one with the strongest average local energy.
    2. Track that harmonic over time by searching around the expected bin.
    3. Return the tracked harmonic contour and the harmonic number used.

    Parameters
    ----------
    y : np.ndarray
        Audio waveform.
    sr : int
        Sampling rate.
    f0_est : float or None
        Estimated fundamental frequency in Hz.
    candidate_harmonics : tuple
        Harmonic numbers to test when choosing the strongest overtone.
    n_fft : int
        FFT size for STFT.
    hop_length : int
        Hop length in samples.
    search_bins : int
        Number of bins to search around the expected harmonic peak.

    Returns
    -------
    t_frames : np.ndarray or None
    harmonic_contour : np.ndarray or None
    harmonic_num : int or None
    """
    y = _as_float_array(y)
    if y.size == 0:
        return None, None, None

    # 2.1.0: a 1024-sample Hann window (46 ms at 22.05 kHz) zero-padded to
    # n_fft = 4096. The 2.0.x 2048-sample window (93 ms) averaged the
    # harmonic frequency over about half a vibrato cycle and reduced the
    # measured extent; zero-padding keeps the search grid fine.
    # The hop is 5 ms by default (2.0.x: 512 samples, 23 ms), so that vibrato
    # extrema are sampled as densely as with the other trackers.
    if hop_length is None:
        hop_length = max(1, int(round(0.005 * sr)))
    win_length = int(min(int(win_length), int(n_fft))) if win_length else int(n_fft)
    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
    if D.size == 0:
        return None, None, None

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    t_frames = librosa.frames_to_time(np.arange(D.shape[1]), sr=sr, hop_length=hop_length)

    valid_freqs = freqs >= 50
    if not np.any(valid_freqs):
        return None, None, None

    # If no external f0 estimate is available, derive a coarse one from average spectrum
    if f0_est is None or not np.isfinite(f0_est) or f0_est <= 0:
        avg_amp = np.mean(D[valid_freqs, :], axis=1)
        freqs_valid = freqs[valid_freqs]
        idx_max = np.argmax(avg_amp)
        dominant_freq = freqs_valid[idx_max]
        f0_est = dominant_freq / 2.0 if dominant_freq > 100 else dominant_freq

    if not np.isfinite(f0_est) or f0_est <= 0:
        return None, None, None

    # Choose the best harmonic candidate by average local amplitude
    best_harmonic = 1
    best_score = -np.inf

    tested_harmonics = list(candidate_harmonics) if candidate_harmonics else [1]
    if 1 not in tested_harmonics:
        tested_harmonics = tested_harmonics + [1]

    for h in tested_harmonics:
        expected = h * f0_est
        if expected <= 0 or expected >= freqs[-1]:
            continue

        idx_center = np.argmin(np.abs(freqs - expected))
        start_bin = max(0, idx_center - search_bins)
        end_bin = min(len(freqs), idx_center + search_bins + 1)

        local_energy = np.mean(D[start_bin:end_bin, :])
        if np.isfinite(local_energy) and local_energy > best_score:
            best_score = local_energy
            best_harmonic = h

    harmonic_num = int(best_harmonic)
    expected_track = harmonic_num * f0_est

    harmonic_contour = np.full(D.shape[1], np.nan, dtype=float)

    # Search half-width: the larger of the requested bins (expressed on the
    # 2048-point grid of 2.0.x, so that the width in Hz is unchanged) and
    # +/-150 cents around the expected harmonic.
    bin_hz_grid = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    width_hz = max(int(search_bins) * float(sr) / 2048.0,
                   expected_track * (2.0 ** (150.0 / 1200.0) - 1.0))
    frame_search_bins = max(1, int(np.ceil(width_hz / bin_hz_grid)))

    for i in range(D.shape[1]):
        spectrum = D[:, i]
        idx_center = np.argmin(np.abs(freqs - expected_track))
        start_bin = max(0, idx_center - frame_search_bins)
        end_bin = min(len(freqs), idx_center + frame_search_bins + 1)

        local_amp = spectrum[start_bin:end_bin]
        if local_amp.size == 0 or np.nanmax(local_amp) <= 0:
            continue

        k_peak = start_bin + int(np.argmax(local_amp))
        # 2.1.0: quadratic interpolation of the log-magnitude peak. The 2.0.x
        # bin-centre estimate was quantized to sr / n_fft (10.8 Hz at
        # 22.05 kHz with n_fft = 2048).
        bin_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
        freq_est = freqs[k_peak] + _qifft_offset(spectrum, k_peak) * bin_hz
        harmonic_contour[i] = freq_est

    harmonic_contour = _sanitize_pitch_track(harmonic_contour)

    if not np.any(np.isfinite(harmonic_contour)):
        return None, None, None

    return t_frames, harmonic_contour, harmonic_num