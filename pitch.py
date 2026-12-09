# pitch.py

import os
import numpy as np
import pandas as pd
import librosa
import parselmouth
from scipy import fft
from sfeeds import extract_pitch_sfeeds as extract_pitch_with_sfeeds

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


def extract_pitch_with_yin(
    audio_data,
    sr,
    fmin=50.0,
    fmax=1500.0,
    file_path=None,
    time_step=0.005,
    frame_length=2048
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
    frame_length : int
        Analysis frame length in samples.

    Returns
    -------
    times : np.ndarray
    f0 : np.ndarray
    """
    audio_data = _as_float_array(audio_data)
    hop_length = max(1, int(round(time_step * sr)))

    f0, _, _ = librosa.pyin(
        audio_data,
        sr=sr,
        fmin=float(fmin),
        fmax=float(fmax),
        frame_length=int(frame_length),
        hop_length=hop_length
    )

    f0 = _sanitize_pitch_track(f0, fmin=fmin, fmax=fmax)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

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

        peak_freq = hps_freqs[valid][np.argmax(hps_log[valid])]

        # Harmonic correction: prefer a lower subharmonic if supported by the original spectrum
        for h in range(int(num_harmonics), 1, -1):
            possible_f0 = peak_freq / h
            if fmin <= possible_f0 <= fmax:
                idx = np.argmin(np.abs(freqs - possible_f0))
                if 0 <= idx < len(spectrum) and spectrum[idx] > 0.1 * np.nanmax(spectrum):
                    peak_freq = possible_f0
                    break

        if fmin <= peak_freq <= fmax:
            f0[i] = peak_freq

    f0 = _sanitize_pitch_track(f0, fmin=fmin, fmax=fmax)
    _save_pitch_txt(file_path, "_pitch_hps.txt", times, f0)
    return times, f0


def extract_pitch_with_reaper(audio_data, sr, fmin=50.0, fmax=1500.0, file_path=None):
    """
    Extract pitch using REAPER (pyreaper wrapper).

    This method is optional. If pyreaper is not installed, a clear error is raised
    only when the REAPER method is explicitly requested.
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

    try:
        reaper_output = pyreaper.reaper(audio_data_int16, sr, minf0=fmin, maxf0=fmax)
    except Exception as e:
        print(f"REAPER pitch extraction failed: {str(e)}")
        raise

    if len(reaper_output) < 4:
        raise ValueError(f"Unexpected REAPER output format: got {len(reaper_output)} outputs")

    _, _, f0_times, f0_values = reaper_output[:4]
    times = _as_float_array(f0_times)
    f0 = _sanitize_pitch_track(f0_values, fmin=fmin, fmax=fmax)

    _save_pitch_txt(file_path, "_pitch_reaper.txt", times, f0)

    valid_count = np.sum(np.isfinite(f0))
    if len(f0) == 0 or valid_count < max(3, int(len(f0) * 0.1)):
        raise ValueError(f"Too few valid pitch points extracted by REAPER: {valid_count}/{len(f0)}")

    return times, f0


########################################
# HARMONIC PITCH EXTRACTION
########################################

def extract_harmonic_pitch(y, sr, f0_est=None, candidate_harmonics=(2, 3, 4, 5), n_fft=2048, hop_length=512, search_bins=4):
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

    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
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

    for i in range(D.shape[1]):
        spectrum = D[:, i]
        idx_center = np.argmin(np.abs(freqs - expected_track))
        start_bin = max(0, idx_center - search_bins)
        end_bin = min(len(freqs), idx_center + search_bins + 1)

        local_amp = spectrum[start_bin:end_bin]
        if local_amp.size == 0 or np.nanmax(local_amp) <= 0:
            continue

        local_idx = np.argmax(local_amp)
        freq_est = freqs[start_bin + local_idx]
        harmonic_contour[i] = freq_est

    harmonic_contour = _sanitize_pitch_track(harmonic_contour)

    if not np.any(np.isfinite(harmonic_contour)):
        return None, None, None

    return t_frames, harmonic_contour, harmonic_num