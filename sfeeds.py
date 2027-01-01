# sfeeds.py

import os
import traceback
import numpy as np
import pandas as pd
import parselmouth
from parselmouth import WindowShape
from parselmouth.praat import call


########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    """
    Convert input to a 1-D float numpy array.
    """
    return np.asarray(x, dtype=float).ravel()


def _sanitize_f0_track(f0, fmin=50.0, fmax=700.0):
    """
    Convert invalid or out-of-range values to NaN.
    """
    f0 = _as_float_array(f0)
    invalid = ~np.isfinite(f0) | (f0 <= 0)
    f0[invalid] = np.nan

    if fmin is not None:
        f0[f0 < float(fmin)] = np.nan
    if fmax is not None:
        f0[f0 > float(fmax)] = np.nan

    return f0


def _copy_sound(sound):
    """
    Create a copy of a Parselmouth Sound object.
    """
    return parselmouth.Sound(sound.values, sampling_frequency=sound.sampling_frequency)


def _save_pitch_txt(file_path, times, f0s):
    """
    Save SFEEDS pitch track as a TXT file next to the source file.
    """
    if file_path is None:
        return None

    out_txt = os.path.splitext(file_path)[0] + "_pitch_sfeeds.txt"
    df = pd.DataFrame({
        "time_s": _as_float_array(times),
        "f0_Hz": _as_float_array(f0s)
    })
    df.to_csv(out_txt, sep="\t", index=False, header=["time_s", "f0_Hz"])
    return out_txt


########################################
# CORE SFEEDS STEPS
########################################

def normalize_intensity_and_get_global_peak(sound, target_dB=70):
    """
    Normalize sound intensity and estimate the global LTAS peak level.

    A copy of the sound is used so the original object is not modified in place.
    """
    snd = _copy_sound(sound)
    snd.scale_intensity(target_dB)

    # LTAS bandwidth kept as in the current implementation
    ltas = call(snd, "To Ltas", 100.0)
    global_peak_dB = call(ltas, "Get maximum", 0, 0, "Parabolic")
    return snd, float(global_peak_dB)


def extract_gaussian_frames(sound, frame_length=0.1, time_step=0.0033):
    """
    Extract overlapping Gaussian-windowed frames from a Praat Sound.

    This implementation safely handles short sounds and avoids overshooting
    the signal duration.
    """
    total_duration = float(sound.get_total_duration())

    if total_duration <= 0:
        return []

    if frame_length <= 0:
        raise ValueError("frame_length must be positive.")
    if time_step <= 0:
        raise ValueError("time_step must be positive.")

    max_start = max(0.0, total_duration - frame_length)

    if total_duration <= frame_length:
        starts = [0.0]
    else:
        starts = list(np.arange(0.0, max_start + 1e-12, time_step))
        if len(starts) == 0:
            starts = [0.0]
        if starts[-1] < max_start:
            starts.append(max_start)

    frames = []
    for start in starts:
        end = min(start + frame_length, total_duration)
        if end <= start:
            continue

        part = sound.extract_part(
            from_time=start,
            to_time=end,
            window_shape=WindowShape.GAUSSIAN1,
            relative_width=1.0,
            preserve_times=True
        )
        frames.append(part)

    return frames


def analyze_frame_ltas(frame, max_freq=700):
    """
    Compute LTAS-based descriptors for one frame.
    """
    ltas = call(frame, "To Ltas", 6.0)

    full_max_dB = call(ltas, "Get maximum", 0, 0, "none")
    dominant_peak_dB = call(ltas, "Get maximum", 50, max_freq, "parabolic")
    dominant_peak_Hz = call(ltas, "Get frequency of maximum", 50, max_freq, "parabolic")

    if not np.isfinite(dominant_peak_Hz) or dominant_peak_Hz <= 0:
        return full_max_dB, np.nan, np.nan, [], ltas

    subbands = []
    for z in range(2, 8):
        start = (z - 1) / 8.0 * dominant_peak_Hz
        end = z / 8.0 * dominant_peak_Hz

        if end <= start or start <= 0:
            subbands.append((np.nan, np.nan))
            continue

        try:
            dB = call(ltas, "Get maximum", start, end, "parabolic")
            Hz = call(ltas, "Get frequency of maximum", start, end, "parabolic")
        except Exception:
            dB, Hz = np.nan, np.nan

        subbands.append((Hz, dB))

    return float(full_max_dB), float(dominant_peak_Hz), float(dominant_peak_dB), subbands, ltas


def dominant_spectrum_test(dominant_peak_Hz, dominant_peak_dB, subbands, diff1=10):
    """
    Select a likely F0 candidate based on the dominant spectral peak and lower subbands.
    """
    if not np.isfinite(dominant_peak_Hz) or not np.isfinite(dominant_peak_dB):
        return np.nan, np.nan

    for i in range(len(subbands) - 1):
        hz_i, dB_i = subbands[i]
        hz_next, dB_next = subbands[i + 1]

        if not np.isfinite(dB_i):
            continue

        if dB_i > dominant_peak_dB - diff1:
            if not np.isfinite(dB_next) or dB_i >= dB_next:
                return hz_i, dB_i
            elif dB_next > dominant_peak_dB - diff1:
                return hz_next, dB_next

    return dominant_peak_Hz, dominant_peak_dB


def sequential_spectrum_test(ltas, prev_f0_Hz, prev_f0_dB, full_frame_dB, diff2=10, noise_threshold=20):
    """
    Track continuity with the previously estimated F0.
    """
    if not np.isfinite(prev_f0_Hz) or not np.isfinite(prev_f0_dB):
        return None
    if prev_f0_Hz <= 0 or prev_f0_dB == 0:
        return None

    lower = 0.9 * prev_f0_Hz
    upper = 1.1 * prev_f0_Hz

    if upper <= lower or lower <= 0:
        return None

    try:
        dB = call(ltas, "Get maximum", lower, upper, "parabolic")
        Hz = call(ltas, "Get frequency of maximum", lower, upper, "parabolic")
    except Exception:
        return None

    if not np.isfinite(dB) or not np.isfinite(Hz):
        return None

    if abs(dB - prev_f0_dB) <= diff2 and dB > full_frame_dB - noise_threshold:
        return float(Hz), float(dB)

    return None


def harmonic_correction(ltas, f0_Hz, f0_dB, full_frame_dB, diff3=10, noise_threshold=20):
    """
    Check whether a lower harmonic candidate gives a better F0 estimate.
    """
    if not np.isfinite(f0_Hz) or not np.isfinite(f0_dB) or f0_Hz <= 0:
        return f0_Hz, f0_dB

    corrected_Hz, corrected_dB = f0_Hz, f0_dB

    for factor in [0.5, 2.0 / 3.0]:
        lower = factor * f0_Hz - 10.0
        upper = factor * f0_Hz + 10.0

        if lower <= 0 or upper <= lower:
            continue

        try:
            dB = call(ltas, "Get maximum", lower, upper, "parabolic")
            Hz = call(ltas, "Get frequency of maximum", lower, upper, "parabolic")
        except Exception:
            continue

        if not np.isfinite(dB) or not np.isfinite(Hz):
            continue

        if dB > f0_dB - diff3 and dB > full_frame_dB - noise_threshold:
            corrected_Hz, corrected_dB = float(Hz), float(dB)

    return corrected_Hz, corrected_dB


def finalize_frame_f0(f0_Hz, f0_dB, global_max_dB, full_frame_dB, silence_threshold=30, min_f0_Hz=50):
    """
    Final decision for one frame F0.
    """
    if not np.isfinite(f0_Hz) or not np.isfinite(f0_dB):
        return 0.0

    if f0_dB < global_max_dB - silence_threshold:
        return 0.0
    if f0_Hz < min_f0_Hz:
        return 0.0

    return float(f0_Hz)


########################################
# MAIN SFEEDS ROUTINE
########################################

def run_sfeeds(
    sound,
    frame_length=0.1,
    time_step=0.0033,
    avg_int=70,
    max_freq=700,
    diff1=10,
    diff2=10,
    diff3=10,
    silence_threshold=30,
    noise_threshold=20,
    min_f0_Hz=50
):
    """
    Run the SFEEDS pitch extraction algorithm and return a 2-column contour:
    [time_s, f0_Hz]
    """
    try:
        sound_norm, global_max_dB = normalize_intensity_and_get_global_peak(sound, avg_int)
        frames = extract_gaussian_frames(sound_norm, frame_length, time_step)

        if not frames:
            return np.empty((0, 2), dtype=float)

        f0_contour = []
        prev_f0_Hz = np.nan
        prev_f0_dB = np.nan

        for i, frame in enumerate(frames):
            # Use the actual extracted frame boundaries.  The final frame may
            # be appended at ``max_start`` and therefore does not necessarily
            # lie on the regular ``i * time_step`` grid.
            time_center = 0.5 * (float(frame.xmin) + float(frame.xmax))

            full_frame_dB, dom_Hz, dom_dB, subbands, ltas = analyze_frame_ltas(frame, max_freq=max_freq)
            f0_Hz, f0_dB = dominant_spectrum_test(dom_Hz, dom_dB, subbands, diff1=diff1)

            seq_result = sequential_spectrum_test(
                ltas,
                prev_f0_Hz,
                prev_f0_dB,
                full_frame_dB,
                diff2=diff2,
                noise_threshold=noise_threshold
            )
            if seq_result is not None:
                f0_Hz, f0_dB = seq_result

            f0_Hz, f0_dB = harmonic_correction(
                ltas,
                f0_Hz,
                f0_dB,
                full_frame_dB,
                diff3=diff3,
                noise_threshold=noise_threshold
            )

            final_f0 = finalize_frame_f0(
                f0_Hz,
                f0_dB,
                global_max_dB,
                full_frame_dB,
                silence_threshold=silence_threshold,
                min_f0_Hz=min_f0_Hz
            )

            f0_contour.append((time_center, final_f0))

            prev_f0_Hz = final_f0 if final_f0 > 0 else np.nan
            prev_f0_dB = f0_dB if final_f0 > 0 else np.nan

        return np.asarray(f0_contour, dtype=float)

    except Exception as e:
        print("Error in run_sfeeds():")
        traceback.print_exc()
        raise e


def measure_harmonic(audio_data, sr, times, centers_hz, half_width_cents, frame_length=0.1):
    """
    Frequency of the strongest peak near ``centers_hz`` at the given times.

    The frame (100 ms, Gaussian) and the spectrum are those of SFEEDS. Each
    peak is searched within ``half_width_cents`` of its centre. NaN is returned
    when the maximum is at a limit of that interval, where there is no peak.
    Used by the octave guard of ``pitch.py`` (2.2.1, C26).
    """
    if isinstance(audio_data, parselmouth.Sound):
        sound = audio_data
    else:
        sound = parselmouth.Sound(audio_data, sampling_frequency=sr)
    ratio = 2.0 ** (float(half_width_cents) / 1200.0)
    duration = float(sound.get_total_duration())
    result = np.full(len(times), np.nan)
    for i, (time, center) in enumerate(zip(times, centers_hz)):
        frame = sound.extract_part(
            from_time=max(0.0, float(time) - 0.5 * frame_length),
            to_time=min(duration, float(time) + 0.5 * frame_length),
            window_shape=WindowShape.GAUSSIAN1,
            relative_width=1.0,
            preserve_times=True,
        )
        low, high = float(center) / ratio, float(center) * ratio
        peak = call(call(frame, "To Ltas", 6.0), "Get frequency of maximum", low, high, "parabolic")
        if np.isfinite(peak) and 1.001 * low < peak < 0.999 * high:
            result[i] = float(peak)
    return result


########################################
# PUBLIC ENTRY POINT
########################################

def extract_pitch_sfeeds(audio_data, sr, fmin=50.0, fmax=700.0, time_step=0.0033, file_path=None, **kwargs):
    """
    Public SFEEDS entry point compatible with Vibrato Scope.

    Parameters
    ----------
    audio_data : str | np.ndarray | parselmouth.Sound
        Either a file path, a numpy waveform, or a Praat Sound object.
    sr : int
        Sampling rate if audio_data is a numpy array.
    fmin : float
        Minimum valid F0 in Hz.
    fmax : float
        Maximum valid F0 in Hz.
    time_step : float
        Time step between frames.
    file_path : str or None
        Path used for TXT export.

    Returns
    -------
    times : np.ndarray
    f0s : np.ndarray
    """
    if isinstance(audio_data, str):
        print("[SFEEDS] audio_data is path. Loading Sound from file.")
        sound = parselmouth.Sound(audio_data)
    elif isinstance(audio_data, np.ndarray):
        print("[SFEEDS] audio_data is array. Creating Sound from numpy.")
        sound = parselmouth.Sound(audio_data, sampling_frequency=sr)
    elif isinstance(audio_data, parselmouth.Sound):
        print("[SFEEDS] audio_data is already a Praat Sound.")
        sound = audio_data
    else:
        raise ValueError("[SFEEDS] Invalid audio input: expected file path, numpy array, or parselmouth.Sound.")

    if sound is None:
        raise ValueError("[SFEEDS] Sound object could not be created.")

    f0_contour = run_sfeeds(
        sound,
        time_step=time_step,
        max_freq=fmax,
        min_f0_Hz=fmin
    )

    if f0_contour.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    times = _as_float_array(f0_contour[:, 0])
    f0s = _sanitize_f0_track(f0_contour[:, 1], fmin=fmin, fmax=fmax)

    _save_pitch_txt(file_path, times, f0s)
    return times, f0s