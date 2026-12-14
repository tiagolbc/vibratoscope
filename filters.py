# filters.py

import logging

import numpy as np
from scipy.signal import butter, filtfilt, medfilt

_LOG = logging.getLogger(__name__)

########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    """
    Convert input to a 1-D float numpy array.
    """
    return np.asarray(x, dtype=float).ravel()


def _interp_nans_1d(x):
    """
    Linearly interpolate NaNs in a 1-D array.

    If all values are NaN, returns the array unchanged.
    """
    x = _as_float_array(x).copy()

    if np.isnan(x).any():
        n = x.size
        idx = np.arange(n)
        valid = ~np.isnan(x)

        if valid.sum() == 0:
            return x

        x[~valid] = np.interp(idx[~valid], idx[valid], x[valid])

    return x


def _restore_original_nans(filtered_signal, original_signal):
    """
    Restore NaN positions from the original signal after filtering.
    """
    filtered_signal = _as_float_array(filtered_signal).copy()
    original_signal = _as_float_array(original_signal)

    nan_mask = ~np.isfinite(original_signal)
    filtered_signal[nan_mask] = np.nan
    return filtered_signal


########################################
# OUTLIER FILTERING
########################################

def filter_pitch_outliers(
    pitch_values,
    threshold=5.0,
    method="mad",
    window_size=None,
    min_valid_points=5,
    debug=False,
    times=None,
    max_outlier_run_s=0.25
):
    """
    Filter pitch outliers.

    Parameters
    ----------
    pitch_values : array-like
        Pitch values in Hz.
    threshold : float
        Threshold controlling rejection strength. With method 'mad', frames
        outside median +/- threshold x MAD are removed unless they continue
        the contour without a jump (see the comment in the code).
    method : str
        'mad' for global median absolute deviation filtering,
        'rolling_mad' for local windowed MAD filtering.
    window_size : int or None
        Used only for rolling_mad. If None, defaults to 9.
    min_valid_points : int
        Minimum number of valid pitch points required.
    debug : bool
        If True, a summary is written to the module logger (level DEBUG).
    times : array-like or None
        Frame times in seconds. When given (2.2.0), a run of consecutive
        frames outside the global MAD window that lasts longer than
        ``max_outlier_run_s`` is kept: a sustained stretch at another pitch
        is another note (or a long glide), not an outlier, and the global
        rule used to delete it whole (a second note 400 cents away, for
        example). Runs whose median lies within 6 % of an integer multiple
        or fraction (2, 3, 1/2, 1/3) of the global median are still
        removed, because they are octave or harmonic tracking errors.
    max_outlier_run_s : float
        Longest run treated as an outlier when ``times`` is given.

    Returns
    -------
    np.ndarray
        Filtered pitch contour with outliers replaced by NaN.
    """
    x = _as_float_array(pitch_values)
    filtered = x.copy()

    valid_global = np.isfinite(x) & (x > 0)
    n_valid = int(np.sum(valid_global))

    if n_valid < int(min_valid_points):
        if debug:
            _LOG.debug("Only %d valid pitch points before filtering; array returned unchanged.", n_valid)
        return filtered

    method = str(method).strip().lower()

    if method == "rolling_mad":
        if window_size is None:
            window_size = 9
        window_size = int(window_size)
        if window_size < 3:
            window_size = 3
        if window_size % 2 == 0:
            window_size += 1

        for i in range(len(x)):
            if not np.isfinite(x[i]) or x[i] <= 0:
                filtered[i] = np.nan
                continue

            start = max(0, i - window_size // 2)
            end = min(len(x), i + window_size // 2 + 1)

            window = x[start:end]
            valid = np.isfinite(window) & (window > 0)
            if np.sum(valid) < 3:
                continue

            local_vals = window[valid]
            local_med = np.median(local_vals)
            local_mad = np.median(np.abs(local_vals - local_med))

            if local_mad == 0:
                continue

            lower = local_med - threshold * local_mad
            upper = local_med + threshold * local_mad

            if x[i] < lower or x[i] > upper:
                filtered[i] = np.nan

    else:
        # Default: global MAD
        median_val = np.median(x[valid_global])
        mad = np.median(np.abs(x[valid_global] - median_val))

        if mad == 0:
            if debug:
                _LOG.debug("MAD is zero; no outlier filtering applied.")
            return filtered

        lower_bound = median_val - threshold * mad
        upper_bound = median_val + threshold * mad

        keep = np.isfinite(x) & (x >= lower_bound) & (x <= upper_bound) & (x > 0)
        in_window = keep.copy()
        if times is not None:
            t = _as_float_array(times)
            if t.size == x.size:
                out = valid_global & ~keep
                edges = np.flatnonzero(np.diff(np.concatenate([[0], out.astype(int), [0]])))
                runs = []
                for start, stop in zip(edges[::2], edges[1::2]):
                    # A vibrato cycle of another note can dip into the window
                    # for a few frames; such short returns do not end the run.
                    if runs and (t[start] - t[runs[-1][1] - 1]) <= 0.5 * float(max_outlier_run_s):
                        runs[-1][1] = stop
                    else:
                        runs.append([start, stop])
                for start, stop in runs:
                    duration = t[stop - 1] - t[start]
                    if not (np.isfinite(duration) and duration > float(max_outlier_run_s)):
                        continue
                    inside = out[start:stop]
                    ratio = float(np.median(x[start:stop][inside])) / median_val
                    harmonic = any(abs(ratio / k - 1.0) < 0.06 for k in (2.0, 3.0, 0.5, 1.0 / 3.0))
                    if not harmonic:
                        keep[start:stop] |= inside
        # 2.2.0: frames outside the window that continue the contour from a
        # frame inside it without a jump are part of the contour, not
        # outliers (an octave error or a spike is separated from the
        # contour by a jump on both sides). The global window is 5 MAD around the median; for a
        # vibrato whose cycle is not symmetric about its median (deep narrow
        # troughs, for example) it cut the extreme of every cycle, and the
        # half-extent was then measured on the interpolated stumps. A jump
        # is a frame-to-frame step larger than 1.5 times the 99th percentile
        # of the steps between consecutive frames inside the window (at
        # least 10 cents).
        flagged = valid_global & ~keep
        if np.any(flagged):
            logx = np.full(x.shape, np.nan)
            logx[valid_global] = 1200.0 * np.log2(x[valid_global])
            step = np.abs(np.diff(logx))
            inlier_step = step[in_window[1:] & in_window[:-1] & np.isfinite(step)]
            if inlier_step.size >= 10:
                limit = max(10.0, 1.5 * float(np.percentile(inlier_step, 99)))
                edges = np.flatnonzero(np.diff(np.concatenate([[0], flagged.astype(int), [0]])))
                for start, stop in zip(edges[::2], edges[1::2]):
                    # Keep the frames that can be reached from a frame inside
                    # the window, on either side, without a jump.
                    i = start
                    while i < stop and i > 0 and keep[i - 1] and step[i - 1] <= limit:
                        keep[i] = True
                        i += 1
                    j = stop - 1
                    while j >= i and j + 1 < x.size and keep[j + 1] and step[j] <= limit:
                        keep[j] = True
                        j -= 1
        filtered = np.where(keep, x, np.nan)

    if debug:
        valid_after = int(np.sum(np.isfinite(filtered) & (filtered > 0)))
        _LOG.debug("Pitch filtering: %d valid points before, %d after (method=%s, threshold=%s)",
                   n_valid, valid_after, method, threshold)

    return filtered


########################################
# OPTIONAL PRE-SMOOTHING
########################################

def median_filter_signal(signal, kernel_size=3, preserve_nans=True):
    """
    Apply a median filter to a 1-D signal.

    Useful before peak/trough detection when small isolated spikes remain.
    """
    x = _as_float_array(signal)

    kernel_size = int(kernel_size)
    if kernel_size < 1:
        return x.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1

    x_interp = _interp_nans_1d(x)
    y = medfilt(x_interp, kernel_size=kernel_size)

    if preserve_nans:
        y = _restore_original_nans(y, x)

    return y


########################################
# FILTER DESIGN
########################################

def butter_bandpass(lowcut, highcut, fs, order=4):
    """
    Design a Butterworth band-pass filter.

    Parameters
    ----------
    lowcut : float
        Low cutoff frequency in Hz.
    highcut : float
        High cutoff frequency in Hz.
    fs : float
        Sampling rate in Hz.
    order : int
        Filter order.

    Returns
    -------
    b, a : np.ndarray, np.ndarray
        Filter coefficients.
    """
    fs = float(fs)
    lowcut = float(lowcut)
    highcut = float(highcut)
    order = int(order)

    if fs <= 0:
        raise ValueError("fs must be positive.")
    if lowcut <= 0 or highcut <= 0:
        raise ValueError("Cutoff frequencies must be positive.")
    if lowcut >= highcut:
        raise ValueError("lowcut must be smaller than highcut.")

    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    if high >= 1.0:
        high = 0.999999
    if low <= 0:
        low = 1e-9
    if low >= high:
        raise ValueError("Invalid normalized cutoff frequencies after scaling.")

    b, a = butter(order, [low, high], btype="band", analog=False)
    return b, a


########################################
# MAIN FILTERING
########################################

def apply_bandpass_filter(
    signal,
    fs,
    lowcut=3.0,
    highcut=9.0,
    order=4,
    preserve_nans=True,
    remove_dc_before_filter=False,
    fallback_center=True
):
    """
    Apply a Butterworth band-pass filter with robust fallbacks.

    Strategy
    --------
    - Converts to 1-D float
    - Interpolates NaN gaps before filtering
    - Uses filtfilt with:
        * method='pad' when the signal is long enough
        * method='gust' when it is too short
    - Optionally restores original NaN positions

    Parameters
    ----------
    signal : array-like
        Input signal.
    fs : float
        Sampling rate in Hz.
    lowcut : float
        Low cutoff frequency in Hz.
    highcut : float
        High cutoff frequency in Hz.
    order : int
        Filter order.
    preserve_nans : bool
        If True, NaN locations from the original signal are restored afterward.
    remove_dc_before_filter : bool
        If True, subtracts the mean before filtering.
    fallback_center : bool
        If all filtering attempts fail, returns a centered version of the interpolated signal.

    Returns
    -------
    np.ndarray
        Filtered signal.
    """
    x_original = _as_float_array(signal)

    if x_original.size == 0:
        return x_original.copy()

    x = _interp_nans_1d(x_original)

    if remove_dc_before_filter and np.any(np.isfinite(x)):
        x = x - np.nanmean(x)

    try:
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    except Exception:
        # If filter design itself fails, return safest fallback
        if fallback_center and np.any(np.isfinite(x)):
            y = x - np.nanmean(x)
        else:
            y = x.copy()

        if preserve_nans:
            y = _restore_original_nans(y, x_original)
        return y

    n = max(len(a), len(b))
    default_padlen = 3 * (n - 1)
    # VibratoScope 2.1.0: the SciPy default pad (3 * (filter order terms - 1),
    # i.e. 24 samples for a 4th-order band-pass) is far shorter than the
    # impulse response of a narrow 3-9 Hz band-pass at 100 Hz.  The resulting
    # start/end transients displaced the first and last extrema by up to 8%.
    # The odd-extension pad is therefore extended to three periods of the
    # low cutoff frequency (1 s for 3 Hz), limited by the signal length.
    long_padlen = int(round(3.0 * float(fs) / max(float(lowcut), 1e-6)))
    padlen = min(x.size - 1, max(default_padlen, long_padlen))

    try:
        if x.size <= default_padlen:
            # Too short for pad mode
            y = filtfilt(b, a, x, method="gust")
        else:
            y = filtfilt(b, a, x, method="pad", padtype="odd", padlen=padlen)
    except Exception:
        try:
            y = filtfilt(b, a, x, method="gust")
        except Exception:
            if fallback_center and np.any(np.isfinite(x)):
                y = x - np.nanmean(x)
            else:
                y = x.copy()

    if preserve_nans:
        y = _restore_original_nans(y, x_original)

    return np.asarray(y, dtype=float)


def preprocess_vibrato_contour(
    cents_contour,
    fs,
    lowcut=3.0,
    highcut=9.0,
    order=4,
    median_kernel_size=None,
    preserve_nans=True
):
    """
    Optional preprocessing helper for vibrato analysis.

    This is useful when you want one function to:
    1. apply band-pass filtering
    2. optionally apply a light median filter afterward

    Parameters
    ----------
    cents_contour : array-like
        Input contour in cents.
    fs : float
        Sampling rate in Hz.
    lowcut : float
        Low cutoff frequency in Hz.
    highcut : float
        High cutoff frequency in Hz.
    order : int
        Butterworth filter order.
    median_kernel_size : int or None
        Optional median filter kernel size after band-pass filtering.
    preserve_nans : bool
        Whether to restore original NaN positions.

    Returns
    -------
    np.ndarray
        Preprocessed contour.
    """
    y = apply_bandpass_filter(
        cents_contour,
        fs=fs,
        lowcut=lowcut,
        highcut=highcut,
        order=order,
        preserve_nans=preserve_nans
    )

    if median_kernel_size is not None and int(median_kernel_size) > 1:
        y = median_filter_signal(y, kernel_size=int(median_kernel_size), preserve_nans=preserve_nans)

    return y