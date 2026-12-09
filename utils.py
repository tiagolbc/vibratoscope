# utils.py

import math
import numpy as np
from scipy.interpolate import interp1d, PchipInterpolator

########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    """
    Convert input to a 1-D float numpy array.
    """
    return np.asarray(x, dtype=float).ravel()


def _prepare_xy_for_interpolation(times, values):
    """
    Prepare and sanitize x/y vectors for interpolation.

    - removes NaN/inf
    - sorts by time
    - removes duplicated time points, keeping the first occurrence

    Returns
    -------
    x, y : np.ndarray
        Cleaned arrays ready for interpolation.
    """
    times = _as_float_array(times)
    values = _as_float_array(values)

    valid = np.isfinite(times) & np.isfinite(values)
    x = times[valid]
    y = values[valid]

    if len(x) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    x_unique, unique_idx = np.unique(x, return_index=True)
    y_unique = y[unique_idx]

    return x_unique, y_unique


########################################
# UTILITY FUNCTIONS
########################################



def make_uniform_time_grid(t_min, t_max, sample_rate):
    """Build an exactly uniform time grid with spacing ``1 / sample_rate``.

    The previous implementation used ``numpy.linspace`` with a sample count
    derived by flooring the duration.  When the duration was not an exact
    multiple of the target step, the resulting spacing was slightly different
    from the requested sampling period.  That matters for rate estimates that
    assume a true 100 Hz internal grid.

    The returned grid never extends beyond ``t_max`` (apart from floating-point
    tolerance) and keeps a constant step throughout.
    """
    t_min = float(t_min)
    t_max = float(t_max)
    sample_rate = float(sample_rate)

    if not (np.isfinite(t_min) and np.isfinite(t_max)):
        return np.array([], dtype=float)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if t_max < t_min:
        return np.array([], dtype=float)

    step = 1.0 / sample_rate
    duration = t_max - t_min
    # Small tolerance protects exact-multiple durations from losing the last
    # point because of binary floating-point representation.
    n = int(np.floor(duration * sample_rate + 1e-10)) + 1
    n = max(n, 1)
    grid = t_min + np.arange(n, dtype=float) * step

    tol = max(1e-12, step * 1e-9)
    if grid.size and grid[-1] > t_max + tol:
        grid = grid[grid <= t_max + tol]
    return grid


def refine_extremum_parabolic(times, values, index, kind=None, max_shift_fraction=0.5):
    """Estimate an extremum time between samples with a local parabola.

    Parameters
    ----------
    times, values : array-like
        Time and signal vectors.
    index : int
        Integer index returned by a peak/trough detector.
    kind : {"peak", "trough", None}
        Optional curvature check.  A peak requires a concave parabola and a
        trough a convex parabola.
    max_shift_fraction : float
        Maximum displacement from the integer sample expressed as a fraction
        of the smaller neighbouring time step.  For a true sampled local
        extremum, the three-point parabolic vertex lies within half a sample.

    Returns
    -------
    float
        Refined time.  Falls back to the original sample time when refinement
        is unsafe or unavailable.
    """
    t = _as_float_array(times)
    y = _as_float_array(values)
    idx = int(index)

    n = min(t.size, y.size)
    if idx < 0 or idx >= n:
        return np.nan
    fallback = float(t[idx]) if np.isfinite(t[idx]) else np.nan
    if idx == 0 or idx >= n - 1:
        return fallback

    x3 = t[idx - 1:idx + 2]
    y3 = y[idx - 1:idx + 2]
    if not (np.all(np.isfinite(x3)) and np.all(np.isfinite(y3))):
        return fallback
    if not (x3[0] < x3[1] < x3[2]):
        return fallback

    x0 = float(x3[1])
    xr = x3 - x0
    try:
        a, b, _ = np.polyfit(xr, y3, 2)
    except Exception:
        return fallback

    scale = max(1.0, float(np.nanmax(np.abs(y3))))
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a) <= np.finfo(float).eps * scale:
        return fallback

    kind_norm = str(kind).strip().lower() if kind is not None else ""
    if kind_norm == "peak" and a >= 0:
        return fallback
    if kind_norm == "trough" and a <= 0:
        return fallback

    shift = -b / (2.0 * a)
    if not np.isfinite(shift):
        return fallback

    local_step = min(float(x3[1] - x3[0]), float(x3[2] - x3[1]))
    max_shift = max(0.0, float(max_shift_fraction)) * local_step
    if max_shift <= 0:
        return fallback
    shift = float(np.clip(shift, -max_shift, max_shift))
    return x0 + shift


def interpolate_local_quadratic(times, values, index, target_time):
    """Evaluate a signal at a nearby sub-sample time.

    A local quadratic through the integer extremum and its two neighbours is
    used when possible.  Linear interpolation is used as a safe fallback.
    """
    t = _as_float_array(times)
    y = _as_float_array(values)
    idx = int(index)
    target_time = float(target_time)
    n = min(t.size, y.size)

    if idx < 0 or idx >= n or not np.isfinite(target_time):
        return np.nan
    fallback = float(y[idx]) if np.isfinite(y[idx]) else np.nan

    if idx == 0 or idx >= n - 1:
        return fallback

    x3 = t[idx - 1:idx + 2]
    y3 = y[idx - 1:idx + 2]
    if np.all(np.isfinite(x3)) and np.all(np.isfinite(y3)) and x3[0] < x3[1] < x3[2]:
        x0 = float(x3[1])
        try:
            coef = np.polyfit(x3 - x0, y3, 2)
            value = np.polyval(coef, target_time - x0)
            if np.isfinite(value):
                return float(value)
        except Exception:
            pass

    valid = np.isfinite(t) & np.isfinite(y)
    if np.sum(valid) >= 2:
        try:
            return float(np.interp(target_time, t[valid], y[valid]))
        except Exception:
            pass
    return fallback


def frequency_to_note_name(freq, ref_hz=440.0):
    """
    Convert a frequency in Hz to a musical note name.

    Parameters
    ----------
    freq : float
        Frequency in Hz.
    ref_hz : float
        Reference tuning frequency for A4.

    Returns
    -------
    str
        Note name such as 'A4', or 'N/A' if invalid.
    """
    try:
        freq = float(freq)
    except (TypeError, ValueError):
        return "N/A"

    if not np.isfinite(freq) or freq <= 0:
        return "N/A"

    note_number = 12 * math.log2(freq / ref_hz) + 69
    note_number_int = int(round(note_number))

    note_names = ["C", "C#", "D", "D#", "E", "F",
                  "F#", "G", "G#", "A", "A#", "B"]
    octave = note_number_int // 12 - 1
    note = note_names[note_number_int % 12]
    return f"{note}{octave}"


def sample_entropy(time_series, m=2, r=None, distance="chebyshev", debug=False):
    """
    Compute Sample Entropy (SampEn) of a time series.

    Parameters
    ----------
    time_series : array-like
        Input time series.
    m : int, optional
        Embedding dimension. Default is 2.
    r : float or None, optional
        Matching tolerance. If None, uses 0.2 * std(series).
    distance : str, optional
        Distance metric: 'chebyshev', 'euclidean', or 'manhattan'.
    debug : bool, optional
        If True, prints intermediate phi(m) values.

    Returns
    -------
    float
        SampEn value, np.nan if insufficient data, or np.inf if no matches.

    Notes
    -----
    - This implementation removes non-finite values before analysis.
    - For a perfectly constant series, returns 0.0.
    - No multiplicative small-sample factor is applied.  The returned value
      is the conventional ``-log(A/B)`` Sample Entropy estimate.
    """
    x = _as_float_array(time_series)
    x = x[np.isfinite(x)]

    N = len(x)

    if m < 1:
        raise ValueError("m must be at least 1")
    if N < m + 1:
        return np.nan

    std_x = np.std(x, ddof=0)

    if r is None:
        r = 0.2 * std_x

    if r < 0:
        raise ValueError("r must be non-negative")

    # Perfectly constant time series -> maximally regular
    if std_x == 0:
        return 0.0

    if distance == "chebyshev":
        dist_func = lambda a, b: np.max(np.abs(a - b), axis=1)
    elif distance == "euclidean":
        dist_func = lambda a, b: np.sqrt(np.sum((a - b) ** 2, axis=1))
    elif distance == "manhattan":
        dist_func = lambda a, b: np.sum(np.abs(a - b), axis=1)
    else:
        raise ValueError(f"Unknown distance metric: {distance}")

    def _phi(m_len):
        # Richman & Moorman (2000): the same N - m templates are used for
        # lengths m and m + 1 (VibratoScope 2.1.0; previously N - m_len + 1).
        patterns = np.array([x[i:i + m_len] for i in range(N - m)], dtype=float)
        if len(patterns) < 2:
            return 0.0

        count = 0
        for i in range(len(patterns)):
            dists = dist_func(patterns, patterns[i])
            count += np.sum(dists <= r) - 1  # exclude self-match

        denom = len(patterns) * (len(patterns) - 1)
        return count / denom if denom > 0 else 0.0

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    if debug:
        print(f"[DEBUG SampEn] phi(m={m}): {phi_m:.6f}")
        print(f"[DEBUG SampEn] phi(m+1={m + 1}): {phi_m1:.6f}")

    if phi_m == 0 or phi_m1 == 0:
        return np.inf

    return float(-np.log(phi_m1 / phi_m))


def convert_to_cents(pitch_hz, ref_hz=440.0):
    """
    Convert pitch values in Hz to cents relative to ref_hz.

    Parameters
    ----------
    pitch_hz : array-like
        Frequencies in Hz.
    ref_hz : float
        Reference frequency.

    Returns
    -------
    np.ndarray
        Pitch values in cents.
    """
    pitch_hz = _as_float_array(pitch_hz)
    cents = np.full_like(pitch_hz, np.nan, dtype=float)

    valid = np.isfinite(pitch_hz) & (pitch_hz > 0)
    cents[valid] = 1200.0 * np.log2(pitch_hz[valid] / ref_hz)

    return cents


def cents_to_frequency(cents, ref_hz=440.0):
    """
    Convert cents relative to ref_hz back to frequency in Hz.
    """
    cents = _as_float_array(cents)
    freqs = np.full_like(cents, np.nan, dtype=float)

    valid = np.isfinite(cents)
    freqs[valid] = ref_hz * (2.0 ** (cents[valid] / 1200.0))

    return freqs


def remove_mean_or_median(cents_array, use_median=True):
    """
    Center a pitch contour by subtracting either the median or the mean.

    Parameters
    ----------
    cents_array : array-like
        Pitch contour in cents.
    use_median : bool
        If True, subtract median. Otherwise subtract mean.

    Returns
    -------
    np.ndarray
        Centered contour in cents.
    """
    cents_array = _as_float_array(cents_array)
    valid = np.isfinite(cents_array)

    if not np.any(valid):
        return cents_array.copy()

    center_value = np.median(cents_array[valid]) if use_median else np.mean(cents_array[valid])
    return cents_array - center_value


def robust_center(cents_array, method="median"):
    """
    Robust centering helper for future use.

    Parameters
    ----------
    cents_array : array-like
        Pitch contour in cents.
    method : str
        'median' or 'mean'

    Returns
    -------
    np.ndarray
        Centered contour.
    """
    method = str(method).strip().lower()
    return remove_mean_or_median(cents_array, use_median=(method != "mean"))


def resample_to_uniform_time(
    times,
    values,
    new_sr=100,
    method="linear",
    fill_value=np.nan,
    return_interpolator=False
):
    """
    Resample values to a uniform time grid.

    Parameters
    ----------
    times : array-like
        Original time vector.
    values : array-like
        Original values.
    new_sr : float
        Target sample rate for the uniform grid.
    method : str
        Interpolation method:
        - 'linear' : safest for peak/trough detection
        - 'pchip'  : smooth but shape-preserving, often a good compromise
        - 'cubic'  : smoother, but may create overshoot artifacts
    fill_value : float
        Fill value outside interpolation support.
    return_interpolator : bool
        If True, also return the interpolator object.

    Returns
    -------
    t_uniform, v_uniform : np.ndarray, np.ndarray
        Uniform time vector and resampled values.
    interpolator : object, optional
        Returned only if return_interpolator=True.
    """
    x, y = _prepare_xy_for_interpolation(times, values)

    if len(x) < 2:
        if return_interpolator:
            return None, None, None
        return None, None

    t_min = x.min()
    t_max = x.max()

    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
        if return_interpolator:
            return None, None, None
        return None, None

    t_uniform = make_uniform_time_grid(t_min, t_max, new_sr)
    if t_uniform.size < 2:
        if return_interpolator:
            return None, None, None
        return None, None

    method = str(method).strip().lower()

    if method == "pchip":
        interpolator = PchipInterpolator(x, y, extrapolate=False)
        v_uniform = interpolator(t_uniform)
    elif method == "cubic":
        # Requires at least 4 points; otherwise degrade gracefully
        kind = "cubic" if len(x) >= 4 else "linear"
        interpolator = interp1d(
            x,
            y,
            kind=kind,
            bounds_error=False,
            fill_value=fill_value,
            assume_sorted=True
        )
        v_uniform = interpolator(t_uniform)
    elif method == "linear":
        interpolator = interp1d(
            x,
            y,
            kind="linear",
            bounds_error=False,
            fill_value=fill_value,
            assume_sorted=True
        )
        v_uniform = interpolator(t_uniform)
    else:
        raise ValueError("Unknown interpolation method. Use 'linear', 'pchip', or 'cubic'.")

    v_uniform = np.asarray(v_uniform, dtype=float)

    if return_interpolator:
        return t_uniform, v_uniform, interpolator
    return t_uniform, v_uniform


def estimate_sampling_step(times):
    """
    Estimate the median sampling step of a time vector.
    """
    times = _as_float_array(times)
    times = times[np.isfinite(times)]

    if len(times) < 2:
        return np.nan

    diffs = np.diff(np.sort(times))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]

    if len(diffs) == 0:
        return np.nan

    return np.median(diffs)