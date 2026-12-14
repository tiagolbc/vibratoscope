# core.py

import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from utils import refine_extremum_parabolic, interpolate_local_quadratic
from cycle_model import shape_adaptive_extrema

########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    """
    Convert input to a 1-D float numpy array.
    """
    arr = np.asarray(x, dtype=float).ravel()
    return arr


class _ExtremaIndexArray(np.ndarray):
    """Integer extrema indices carrying optional sub-sample metadata.

    The object behaves exactly like a normal ``numpy.ndarray`` for plotting and
    legacy callers.  The attached refined times/values allow the existing
    seven-value return signature of :func:`detect_vibrato_cycles` to remain
    backward compatible while the final cycle table uses sub-sample timing.
    """

    def __new__(
        cls,
        indices,
        refined_times=None,
        refined_measure_values=None,
        refined_raw_values=None,
        extrema_kinds=None,
        extent_source="raw",
    ):
        obj = np.asarray(indices, dtype=int).view(cls)
        obj.refined_times = None if refined_times is None else np.asarray(refined_times, dtype=float)
        obj.refined_measure_values = (
            None if refined_measure_values is None else np.asarray(refined_measure_values, dtype=float)
        )
        obj.refined_raw_values = (
            None if refined_raw_values is None else np.asarray(refined_raw_values, dtype=float)
        )
        obj.extrema_kinds = None if extrema_kinds is None else tuple(extrema_kinds)
        obj.extent_source = str(extent_source)
        obj.subsample_refined = refined_times is not None
        obj.cycle_model_info = None
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.refined_times = getattr(obj, "refined_times", None)
        self.refined_measure_values = getattr(obj, "refined_measure_values", None)
        self.refined_raw_values = getattr(obj, "refined_raw_values", None)
        self.extrema_kinds = getattr(obj, "extrema_kinds", None)
        self.extent_source = getattr(obj, "extent_source", "raw")
        self.subsample_refined = getattr(obj, "subsample_refined", False)
        self.cycle_model_info = getattr(obj, "cycle_model_info", None)


def _nan_safe_moving_average(values, window_size=3):
    """
    NaN-safe moving average used only to stabilize peak/trough detection.
    """
    values = _as_float_array(values)

    if window_size is None or int(window_size) <= 1:
        return values.copy()

    window_size = int(window_size)
    kernel = np.ones(window_size, dtype=float)

    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)

    numerator = np.convolve(filled, kernel, mode="same")
    denominator = np.convolve(valid.astype(float), kernel, mode="same")

    out = np.full_like(values, np.nan, dtype=float)
    mask = denominator > 0
    out[mask] = numerator[mask] / denominator[mask]
    return out


def _build_alternating_extrema(signal, peaks, troughs, min_cross_distance=1):
    """
    Merge peaks and troughs into a strictly alternating sequence.

    If two consecutive extrema have the same type, keep only the more extreme one.
    If two consecutive extrema of opposite type are too close, keep only the one
    with the larger absolute deviation.
    """
    signal = _as_float_array(signal)

    extrema = [(int(i), "peak") for i in peaks] + [(int(i), "trough") for i in troughs]
    extrema.sort(key=lambda x: x[0])

    if not extrema:
        return []

    cleaned = [extrema[0]]

    for idx, kind in extrema[1:]:
        prev_idx, prev_kind = cleaned[-1]

        # Ignore duplicated positions
        if idx == prev_idx:
            continue

        # Same type -> keep the more extreme one
        if kind == prev_kind:
            prev_val = signal[prev_idx]
            curr_val = signal[idx]

            if kind == "peak":
                if curr_val > prev_val:
                    cleaned[-1] = (idx, kind)
            else:  # trough
                if curr_val < prev_val:
                    cleaned[-1] = (idx, kind)
            continue

        # Opposite type but too close -> keep the one with greater absolute deviation
        if (idx - prev_idx) < int(max(1, min_cross_distance)):
            if abs(signal[idx]) > abs(signal[prev_idx]):
                cleaned[-1] = (idx, kind)
            continue

        cleaned.append((idx, kind))

    return cleaned


def compute_middle_pitch_line_from_extrema(
    times_valid,
    values,
    all_idx,
    window_size=5,
    refined_times=None,
    refined_values=None,
):
    """Estimate the intended pitch middle line from identified extrema.

    When sub-sample extrema metadata is available, the baseline is built from
    the refined times and values rather than from integer-grid samples.
    """
    times_valid = _as_float_array(times_valid)
    values = _as_float_array(values)

    if refined_times is None:
        refined_times = getattr(all_idx, "refined_times", None)
    if refined_values is None:
        refined_values = getattr(all_idx, "refined_raw_values", None)

    idx_array = np.asarray(all_idx, dtype=int)

    if len(times_valid) == 0 or len(values) == 0:
        return np.array([], dtype=float)

    if len(idx_array) == 0:
        mean_val = np.nanmean(values) if np.any(np.isfinite(values)) else np.nan
        return np.full_like(values, mean_val, dtype=float)

    use_refined = (
        refined_times is not None
        and refined_values is not None
        and len(refined_times) == len(idx_array)
        and len(refined_values) == len(idx_array)
    )

    if use_refined:
        extrema_times = np.asarray(refined_times, dtype=float)
        extrema_values = np.asarray(refined_values, dtype=float)
    else:
        extrema_times = times_valid[idx_array]
        extrema_values = values[idx_array]

    kinds = getattr(all_idx, "extrema_kinds", None)
    if kinds is not None and len(kinds) == len(extrema_times):
        kinds = np.asarray(kinds, dtype=object)
    else:
        kinds = _infer_extrema_kinds(extrema_values)

    finite_extrema = np.isfinite(extrema_times) & np.isfinite(extrema_values)
    if np.sum(finite_extrema) == 0:
        mean_val = np.nanmean(values) if np.any(np.isfinite(values)) else np.nan
        return np.full_like(values, mean_val, dtype=float)

    extrema_times = extrema_times[finite_extrema]
    extrema_values = extrema_values[finite_extrema]
    kinds = kinds[finite_extrema]

    order = np.argsort(extrema_times)
    extrema_times = extrema_times[order]
    extrema_values = extrema_values[order]
    kinds = kinds[order]

    # VibratoScope 2.1.0: the intended middle line is the mean of separately
    # interpolated upper (peak) and lower (trough) envelopes.  The previous
    # centred moving mean over an odd number of alternating extrema leaned
    # toward the extremum type in the majority, which biased rHE by about
    # -A/window (-18% with the default window of 5) even without drift.
    # ``window_size`` is the number of extrema spanned by the smoothing; each
    # envelope is smoothed over half that number of same-kind extrema.
    peak_mask = kinds == "peak"
    trough_mask = kinds == "trough"
    if np.sum(peak_mask) == 0 or np.sum(trough_mask) == 0:
        mean_val = float(np.nanmean(extrema_values))
        return np.full_like(values, mean_val, dtype=float)

    env_window = 1 if window_size is None else max(1, int(round(int(window_size) / 2.0)))

    def _envelope(mask):
        et = extrema_times[mask]
        ev = extrema_values[mask]
        if env_window > 1 and ev.size > 1:
            ev = (
                pd.Series(ev)
                .rolling(window=env_window, center=True, min_periods=1)
                .mean()
                .to_numpy(dtype=float)
            )
        if et.size == 1:
            return np.full_like(times_valid, ev[0], dtype=float)
        return np.interp(times_valid, et, ev, left=ev[0], right=ev[-1])

    return 0.5 * (_envelope(peak_mask) + _envelope(trough_mask))


def _infer_extrema_kinds(extrema_values):
    """Label an alternating extrema sequence as peaks and troughs."""
    v = _as_float_array(extrema_values)
    kinds = np.empty(v.size, dtype=object)
    for i in range(v.size):
        neighbours = []
        if i > 0 and np.isfinite(v[i - 1]):
            neighbours.append(v[i - 1])
        if i + 1 < v.size and np.isfinite(v[i + 1]):
            neighbours.append(v[i + 1])
        ref = np.mean(neighbours) if neighbours else np.nanmean(v)
        kinds[i] = "peak" if v[i] >= ref else "trough"
    return kinds

def compute_half_extents(times_valid, values, all_idx, extent_mode="hoe", rhe_window_size=5):
    """Compute half-extent from successive alternating extrema.

    Refined sub-sample values are used when supplied by
    :func:`detect_vibrato_cycles`; integer-grid values remain the fallback for
    legacy callers.
    """
    times_valid = _as_float_array(times_valid)
    values = _as_float_array(values)

    refined_times = getattr(all_idx, "refined_times", None)
    refined_values = getattr(all_idx, "refined_measure_values", None)
    idx_array = np.asarray(all_idx, dtype=int)

    if len(idx_array) < 2:
        return np.array([], dtype=float), np.full_like(values, np.nan, dtype=float)

    use_refined = (
        refined_times is not None
        and refined_values is not None
        and len(refined_times) == len(idx_array)
        and len(refined_values) == len(idx_array)
    )

    if use_refined:
        extrema_values = np.asarray(refined_values, dtype=float)
        extrema_times = np.asarray(refined_times, dtype=float)
    else:
        extrema_values = values[idx_array]
        extrema_times = times_valid[idx_array]

    extent_mode = str(extent_mode).strip().lower()
    middle_line = compute_middle_pitch_line_from_extrema(
        times_valid,
        values,
        idx_array,
        window_size=rhe_window_size,
        refined_times=extrema_times,
        refined_values=extrema_values,
    )

    if extent_mode == "rhe":
        # Evaluate the intended line at the same refined extrema times.
        valid_mid = np.isfinite(times_valid) & np.isfinite(middle_line)
        if np.sum(valid_mid) >= 2:
            middle_at_extrema = np.interp(
                extrema_times,
                times_valid[valid_mid],
                middle_line[valid_mid],
            )
        else:
            middle_at_extrema = np.full_like(extrema_values, np.nan)

    extents = []
    for i in range(len(idx_array) - 1):
        v1 = extrema_values[i]
        v2 = extrema_values[i + 1]
        if not np.isfinite(v1) or not np.isfinite(v2):
            extents.append(np.nan)
            continue

        if extent_mode == "rhe":
            m1 = middle_at_extrema[i]
            m2 = middle_at_extrema[i + 1]
            if not np.isfinite(m1) or not np.isfinite(m2):
                extents.append(np.nan)
            else:
                extents.append(0.5 * (abs(v1 - m1) + abs(v2 - m2)))
        else:
            extents.append(0.5 * abs(v2 - v1))

    return np.asarray(extents, dtype=float), middle_line

def detect_vibrato_cycles(
    times,
    cents_raw,
    cents_filtered,
    prominence=5,
    distance=5,
    smoothing_window=3,
    extent_mode="hoe",
    extent_source="raw",
    rhe_window_size=5,
    min_cross_distance=None,
    extremum_model="shape_adaptive",
):
    """Detect vibrato half-cycles and refine extrema to sub-sample timing.

    Peak/trough selection still occurs on the filtered detection contour.  The
    returned integer indices are retained for plotting, while a three-point
    parabolic interpolation estimates the actual extremum time between samples.
    Extent is measured from the requested source at those refined times.

    extremum_model="shape_adaptive" (default) applies the cycle model of
    cycle_model.py. Since 2.2.0 it has a single definition: every extremum
    found on the detection contour is timed on the raw contour low-passed at
    20 Hz (extrapolated chord midpoint) and its level is read on the raw
    contour at that time. The band-pass detection contour is used only to
    find and label the extrema, so the 3-9 Hz band no longer smooths the
    cycle-to-cycle timing, removes the rise/fall asymmetry or adds start/end
    transients. Half-cycles crossing an F0 gap longer than 20 ms or with
    peak level <= trough level are rejected (their extent is returned as NaN
    so that filter_vibrato_cycles drops them).
    extremum_model="detection" reproduces the 2.0.x behaviour.
    """
    times = _as_float_array(times)
    cents_raw = _as_float_array(cents_raw)
    cents_filtered = _as_float_array(cents_filtered)

    if not (len(times) == len(cents_raw) == len(cents_filtered)):
        raise ValueError("times, cents_raw, and cents_filtered must have the same length.")

    valid = np.isfinite(times) & np.isfinite(cents_filtered)
    t_valid = times[valid]
    filt_valid = cents_filtered[valid]
    raw_valid = cents_raw[valid]

    empty_idx = _ExtremaIndexArray(np.array([], dtype=int))
    if len(t_valid) < 3:
        return (
            np.array([], dtype=int), np.array([], dtype=int),
            np.array([], dtype=float), np.array([], dtype=float),
            t_valid, raw_valid, empty_idx,
        )

    raw_fallback = np.where(np.isfinite(raw_valid), raw_valid, filt_valid)
    source = str(extent_source).strip().lower()
    if source == "filtered":
        # VibratoScope 2.1.0 audit: the zero-phase band-pass attenuates the
        # contour near its cutoffs (about -10% at 8 Hz and -48% at 9 Hz for
        # the default 3-9 Hz band), so filtered-source extents are biased.
        warnings.warn(
            "extent_source='filtered' underestimates extent near the band-pass "
            "cutoffs; use 'raw' for research measurements.",
            RuntimeWarning,
            stacklevel=2,
        )
    measure_signal = filt_valid.copy() if source == "filtered" else raw_fallback.copy()
    detection_signal = _nan_safe_moving_average(filt_valid, window_size=smoothing_window)

    peaks, _ = find_peaks(detection_signal, prominence=prominence, distance=distance)
    troughs, _ = find_peaks(-detection_signal, prominence=prominence, distance=distance)

    if min_cross_distance is None:
        min_cross_distance = max(1, int(distance) // 2)

    alternating_extrema = _build_alternating_extrema(
        detection_signal, peaks, troughs, min_cross_distance=min_cross_distance
    )

    if len(alternating_extrema) < 2:
        return (
            np.array([], dtype=int), np.array([], dtype=int),
            np.array([], dtype=float), np.array([], dtype=float),
            t_valid, raw_valid, empty_idx,
        )

    integer_indices = np.asarray([idx for idx, _ in alternating_extrema], dtype=int)
    kinds = [kind for _, kind in alternating_extrema]

    refined_times = np.asarray([
        refine_extremum_parabolic(t_valid, detection_signal, idx, kind=kind)
        for idx, kind in alternating_extrema
    ], dtype=float)

    # Enforce strict temporal order.  A pathological local fit falls back to
    # the original integer-grid time rather than creating a negative duration.
    integer_times = t_valid[integer_indices]
    for i in range(len(refined_times)):
        if not np.isfinite(refined_times[i]):
            refined_times[i] = integer_times[i]
        if i > 0 and refined_times[i] <= refined_times[i - 1]:
            refined_times[i] = integer_times[i]

    refined_measure_values = np.asarray([
        interpolate_local_quadratic(t_valid, measure_signal, idx, tr)
        for idx, tr in zip(integer_indices, refined_times)
    ], dtype=float)
    refined_raw_values = np.asarray([
        interpolate_local_quadratic(t_valid, raw_fallback, idx, tr)
        for idx, tr in zip(integer_indices, refined_times)
    ], dtype=float)

    model_info = None
    pair_valid = None
    model = str(extremum_model).strip().lower()
    if model not in ("shape_adaptive", "detection"):
        raise ValueError("extremum_model must be 'shape_adaptive' or 'detection'")
    if model == "shape_adaptive" and source != "filtered":
        res = shape_adaptive_extrema(
            t_valid, raw_valid, integer_indices, kinds, refined_times, refined_raw_values
        )
        refined_times = res["times"]
        refined_raw_values = np.where(np.isfinite(res["values"]), res["values"], np.nan)
        refined_measure_values = refined_raw_values.copy()
        pair_valid = res["pair_valid"]
        model_info = {k: v for k, v in res.items() if k not in ("times", "values", "pair_valid")}
        model_info["n_rejected_half_cycles"] = int(np.sum(~pair_valid))

    all_idx = _ExtremaIndexArray(
        integer_indices,
        refined_times=refined_times,
        refined_measure_values=refined_measure_values,
        refined_raw_values=refined_raw_values,
        extrema_kinds=kinds,
        extent_source=source,
    )
    all_idx.cycle_model_info = model_info

    peaks = np.asarray([idx for idx, kind in alternating_extrema if kind == "peak"], dtype=int)
    troughs = np.asarray([idx for idx, kind in alternating_extrema if kind == "trough"], dtype=int)

    cycle_times = np.diff(refined_times)
    cycle_extents, _ = compute_half_extents(
        t_valid, measure_signal, all_idx,
        extent_mode=extent_mode,
        rhe_window_size=rhe_window_size,
    )
    cycle_extents = np.asarray(cycle_extents, dtype=float)
    if pair_valid is not None and len(pair_valid) == len(cycle_extents):
        cycle_extents[~pair_valid] = np.nan

    return (
        peaks, troughs,
        np.asarray(cycle_times, dtype=float),
        np.asarray(cycle_extents, dtype=float),
        t_valid, raw_valid, all_idx,
    )

def compute_cycle_parameters(
    times_valid,
    raw_values,
    extents,
    all_idx,
    extent_mode="hoe",
    rhe_window_size=5,
    ref_hz=440.0,
):
    """Convert half-cycle arrays into detailed per-half-cycle dictionaries.

    Sub-sample extrema times and values attached by
    :func:`detect_vibrato_cycles` are propagated here, preventing the final GUI
    and CSV pipeline from reverting to integer-grid durations.
    """
    times_valid = _as_float_array(times_valid)
    raw_values = _as_float_array(raw_values)
    extents = _as_float_array(extents)

    refined_times = getattr(all_idx, "refined_times", None)
    refined_raw_values = getattr(all_idx, "refined_raw_values", None)
    idx_array = np.asarray(all_idx, dtype=int)

    cycle_params = []
    if len(extents) == 0 or len(idx_array) < 2:
        return cycle_params

    use_refined = (
        refined_times is not None
        and refined_raw_values is not None
        and len(refined_times) == len(idx_array)
        and len(refined_raw_values) == len(idx_array)
    )
    if use_refined:
        extrema_times = np.asarray(refined_times, dtype=float)
        extrema_raw = np.asarray(refined_raw_values, dtype=float)
    else:
        extrema_times = times_valid[idx_array]
        extrema_raw = raw_values[idx_array]

    kinds_arr = getattr(all_idx, "extrema_kinds", None)
    if kinds_arr is not None and len(kinds_arr) != len(idx_array):
        kinds_arr = None

    extent_mode = str(extent_mode).strip().lower()
    middle_line = compute_middle_pitch_line_from_extrema(
        times_valid,
        raw_values,
        idx_array,
        window_size=rhe_window_size,
        refined_times=extrema_times,
        refined_values=extrema_raw,
    )
    valid_mid = np.isfinite(times_valid) & np.isfinite(middle_line)
    if np.sum(valid_mid) >= 2:
        middle_at_extrema = np.interp(
            extrema_times, times_valid[valid_mid], middle_line[valid_mid]
        )
    else:
        middle_at_extrema = np.full_like(extrema_times, np.nan)

    for i in range(min(len(extents), len(idx_array) - 1)):
        idx1 = int(idx_array[i])
        idx2 = int(idx_array[i + 1])
        t1 = float(extrema_times[i])
        t2 = float(extrema_times[i + 1])
        cycle_time = t2 - t1
        center_time_s = 0.5 * (t1 + t2)

        v1 = float(extrema_raw[i])
        v2 = float(extrema_raw[i + 1])
        full_extent = abs(v2 - v1) if np.isfinite(v1) and np.isfinite(v2) else np.nan

        if extent_mode == "rhe":
            center_cents = np.nanmean([middle_at_extrema[i], middle_at_extrema[i + 1]])
        else:
            center_cents = np.nanmean([v1, v2])

        center_pitch = np.nan
        if np.isfinite(center_cents):
            center_pitch = ref_hz * (2.0 ** (center_cents / 1200.0))

        vibrato_rate = 1.0 / (2.0 * cycle_time) if np.isfinite(cycle_time) and cycle_time > 0 else np.nan
        rfc_cents_per_s = (
            (2.0 * extents[i]) / cycle_time
            if np.isfinite(cycle_time) and cycle_time > 0 and np.isfinite(extents[i])
            else np.nan
        )

        cycle_params.append({
            "center_time_s": center_time_s,
            "cycle_time": cycle_time,
            "half_extent_cents": extents[i],
            "full_extent_cents": full_extent,
            "center_cents": center_cents,
            "center_pitch": center_pitch,
            "vibrato_rate_hz": vibrato_rate,
            "rfc_cents_per_s": rfc_cents_per_s,
            "extent_mode": extent_mode.upper(),
            "extrema_idx_1": idx1,
            "extrema_idx_2": idx2,
            "extrema_time_1_s": t1,
            "extrema_time_2_s": t2,
            "subsample_refined": bool(use_refined),
            "extrema_value_1_cents": v1,
            "extrema_value_2_cents": v2,
            "extrema_kind_1": kinds_arr[i] if kinds_arr is not None else None,
            "extrema_kind_2": kinds_arr[i + 1] if kinds_arr is not None else None,
        })

    return cycle_params

def filter_vibrato_cycles(
    cycle_params,
    min_half_extent=10.0,
    max_half_extent=300.0,
    min_rate_hz=2.0,
    max_rate_hz=15.0
):
    """
    Keep only plausible vibrato half-cycles.

    The original thresholds on half-extent are preserved, and a gentle rate range
    is added to reject clearly implausible events.
    """
    filtered = []

    for cp in cycle_params:
        he = cp.get("half_extent_cents", np.nan)
        rate = cp.get("vibrato_rate_hz", np.nan)

        if not np.isfinite(he):
            continue
        if he < min_half_extent or he > max_half_extent:
            continue

        # 2.2.0: a half-cycle without a defined rate (non-positive or
        # missing duration) is not a plausible vibrato event.
        if not np.isfinite(rate) or rate < min_rate_hz or rate > max_rate_hz:
            continue

        filtered.append(cp)

    return filtered


def exclude_edge_half_cycles(cycle_params, contour_times, contour_values, guard_periods=1.0, max_gap_s=0.05,
                             vibrato_gap_periods=1.0):
    """Remove half-cycles that lie too close to a boundary of the vibrato.

    VibratoScope 2.1.0.  Zero-phase band-pass filtering cannot be evaluated
    reliably within roughly one vibrato period of the start or end of a
    continuous voiced segment: the filter has no signal on one side and the
    first and last extrema are displaced.  A half-cycle is excluded when its
    first extremum lies less than ``guard_periods`` vibrato periods after the
    start of its voiced segment, or its second extremum less than that
    before the end.  The vibrato period is the reciprocal of the median
    half-cycle rate of the supplied cycles.

    VibratoScope 2.2.0.  The same guard is applied where the vibrato itself
    starts or stops inside a voiced segment (a straight stretch before the
    vibrato sets in, or an interruption of the vibrato).  The supplied
    half-cycles form runs; a run ends where the next half-cycle starts more
    than ``vibrato_gap_periods`` vibrato periods after the previous one
    ended, that is, where at least one complete cycle is missing.  The
    extrema next to such a stretch belong to the fade of the vibrato: their
    times are shifted by the changing extent, and they gave rates up to
    25 % too high.  Half-cycles within ``guard_periods`` periods of the
    first or last extremum of a run are excluded.  Set
    ``vibrato_gap_periods`` to None to keep the 2.1.x behaviour.

    Returns
    -------
    kept : list of dict
    n_excluded : int
    """
    cycle_params = list(cycle_params or [])
    if not cycle_params or guard_periods is None or float(guard_periods) <= 0:
        return cycle_params, 0

    t = _as_float_array(contour_times)
    v = _as_float_array(contour_values)
    n = min(t.size, v.size)
    t = t[:n]
    v = v[:n]
    valid = np.isfinite(t) & np.isfinite(v)
    if np.sum(valid) < 2:
        return cycle_params, 0

    tv = t[valid]
    breaks = np.where(np.diff(tv) > float(max_gap_s))[0]
    starts = np.concatenate([[tv[0]], tv[breaks + 1]])
    ends = np.concatenate([tv[breaks], [tv[-1]]])

    rates = np.array([cp.get("vibrato_rate_hz", np.nan) for cp in cycle_params], dtype=float)
    rates = rates[np.isfinite(rates) & (rates > 0)]
    if rates.size == 0:
        return cycle_params, 0
    period_s = 1.0 / float(np.median(rates))
    guard_s = float(guard_periods) * period_s

    # Runs of half-cycles without a missing complete cycle between them.
    run_start = {}
    run_end = {}
    if vibrato_gap_periods is not None:
        timed = [(float(cp.get("extrema_time_1_s", np.nan)), float(cp.get("extrema_time_2_s", np.nan)), i)
                 for i, cp in enumerate(cycle_params)]
        timed = sorted(x for x in timed if np.isfinite(x[0]) and np.isfinite(x[1]))
        gap_s = float(vibrato_gap_periods) * period_s
        run = []
        for item in timed + [None]:
            if item is not None and (not run or item[0] - run[-1][1] <= gap_s + 1e-9):
                run.append(item)
                continue
            if run:
                first, last = run[0][0], run[-1][1]
                for _, _, i in run:
                    run_start[i], run_end[i] = first, last
            run = [item] if item is not None else []

    kept = []
    for i, cp in enumerate(cycle_params):
        t1 = float(cp.get("extrema_time_1_s", np.nan))
        t2 = float(cp.get("extrema_time_2_s", np.nan))
        if not (np.isfinite(t1) and np.isfinite(t2)):
            kept.append(cp)
            continue
        seg = np.where((starts <= t1 + 1e-9) & (ends >= t2 - 1e-9))[0]
        if seg.size == 0:
            continue
        a = starts[seg[0]]
        b = ends[seg[0]]
        if (t1 - a) < guard_s or (b - t2) < guard_s:
            continue
        if i in run_start:
            # A run boundary inside the voiced segment: the vibrato starts or
            # stops there.  (A run that begins at the segment boundary is
            # already covered by the rule above.)
            starts_inside = (run_start[i] - a) >= guard_s
            ends_inside = (b - run_end[i]) >= guard_s
            if (starts_inside and (t1 - run_start[i]) < guard_s - 1e-9) or \
                    (ends_inside and (run_end[i] - t2) < guard_s - 1e-9):
                continue
        kept.append(cp)
    return kept, len(cycle_params) - len(kept)


def compute_jitter_metrics(periods):
    """
    Classic period-perturbation descriptors (local, absolute, RAP, PPQ5, DDP).

    ``periods`` must be a series of consecutive complete-cycle periods
    measured between same-kind extrema. Do not pass doubled half-cycle
    durations: when rise and fall durations differ they alternate, and a
    perfectly periodic vibrato then shows tens of percent of "jitter"
    (audit 2.2.0). For the cycle tables of this program use
    :func:`cycle_model.full_cycle_jitter_metrics`, which also restricts the
    differences to neighbouring cycles.
    """
    periods = _as_float_array(periods)
    periods = periods[np.isfinite(periods) & (periods > 0)]

    N = len(periods)
    if N < 2:
        return {
            "jitter_local_percent": np.nan,
            "jitter_local_abs_ms": np.nan,
            "jitter_rap_percent": np.nan,
            "jitter_ppq5_percent": np.nan,
            "jitter_ddp_percent": np.nan
        }

    mean_period = np.nanmean(periods)
    if not np.isfinite(mean_period) or mean_period <= 0:
        return {
            "jitter_local_percent": np.nan,
            "jitter_local_abs_ms": np.nan,
            "jitter_rap_percent": np.nan,
            "jitter_ppq5_percent": np.nan,
            "jitter_ddp_percent": np.nan
        }

    diffs = np.abs(np.diff(periods))
    jitter_local_percent = np.nanmean(diffs) / mean_period * 100.0
    jitter_local_abs_ms = np.nanmean(diffs) * 1000.0

    if N < 3:
        jitter_rap_percent = np.nan
        jitter_ddp_percent = np.nan
    else:
        rap_diffs = []
        ddp_diffs = []

        for i in range(1, N - 1):
            avg_three = np.nanmean(periods[i - 1:i + 2])
            rap_diffs.append(abs(periods[i] - avg_three))

            diff1 = periods[i] - periods[i - 1]
            diff2 = periods[i + 1] - periods[i]
            ddp_diffs.append(abs(diff1 - diff2))

        jitter_rap_percent = np.nanmean(rap_diffs) / mean_period * 100.0
        jitter_ddp_percent = np.nanmean(ddp_diffs) / mean_period * 100.0

    if N < 5:
        jitter_ppq5_percent = np.nan
    else:
        ppq5_diffs = []
        for i in range(2, N - 2):
            avg_five = np.nanmean(periods[i - 2:i + 3])
            ppq5_diffs.append(abs(periods[i] - avg_five))
        jitter_ppq5_percent = np.nanmean(ppq5_diffs) / mean_period * 100.0

    return {
        "jitter_local_percent": jitter_local_percent,
        "jitter_local_abs_ms": jitter_local_abs_ms,
        "jitter_rap_percent": jitter_rap_percent,
        "jitter_ppq5_percent": jitter_ppq5_percent,
        "jitter_ddp_percent": jitter_ddp_percent
    }


def _sample_sd(x):
    """Sample standard deviation (ddof = 1) of the finite values; NaN below two values."""
    x = _as_float_array(x)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1)) if x.size >= 2 else np.nan


def half_cycle_duration_jitter(cycle_times, start_times=None):
    """Local jitter of half-cycle durations between same-direction neighbours.

    mean |T[i] - T[i-2]| / mean T, as a fraction. Half-cycle i - 2 is the
    previous half-cycle of the same direction (rise with rise, fall with
    fall), so unequal rise and fall durations of a periodic vibrato do not
    count as jitter. When ``start_times`` (start of each half-cycle, s) is
    given, only triplets of contiguous half-cycles are used.
    """
    T = _as_float_array(cycle_times)
    n = T.size
    if n < 3:
        return np.nan
    ok = np.isfinite(T) & (T > 0)
    use = ok[2:] & ok[1:-1] & ok[:-2]
    if start_times is not None:
        st = _as_float_array(start_times)
        if st.size == n:
            tol = 1e-6
            joined = np.abs(st[1:] - (st[:-1] + T[:-1])) <= tol
            use &= joined[1:] & joined[:-1]
    if not np.any(use) or not np.any(ok):
        return np.nan
    d = np.abs(T[2:] - T[:-2])[use]
    mean_t = float(np.mean(T[ok]))
    return float(np.mean(d) / mean_t) if mean_t > 0 else np.nan


def compute_cv(cycle_times, cycle_extents):
    """
    Coefficient of variation (%, sample SD) of half-cycle rate and half-extent.

    The rate is 1 / (2 x half-cycle duration); its CV includes the
    alternation of rise and fall durations of an asymmetric vibrato, so it
    is a half-cycle descriptor, not the cycle-rate CV (see
    cycle_model.summarize_full_cycles). When both arrays have the same
    length, the same half-cycles are used for both values (2.2.0).
    """
    cycle_times = _as_float_array(cycle_times)
    cycle_extents = _as_float_array(cycle_extents)

    valid_times = np.isfinite(cycle_times) & (cycle_times > 0)
    valid_extents = np.isfinite(cycle_extents) & (cycle_extents > 0)
    if cycle_times.size == cycle_extents.size:
        valid_times = valid_extents = valid_times & valid_extents

    if np.sum(valid_times) < 2 or np.sum(valid_extents) < 2:
        return np.nan, np.nan

    vibrato_rates = 1.0 / (2.0 * cycle_times[valid_times])

    mean_rate = np.nanmean(vibrato_rates)
    mean_extent = np.nanmean(cycle_extents[valid_extents])

    cv_rate = np.nan
    cv_extent = np.nan

    if np.isfinite(mean_rate) and mean_rate != 0:
        cv_rate = (np.nanstd(vibrato_rates, ddof=1) / mean_rate) * 100.0

    if np.isfinite(mean_extent) and mean_extent != 0:
        cv_extent = (np.nanstd(cycle_extents[valid_extents], ddof=1) / mean_extent) * 100.0

    return cv_rate, cv_extent


def analyze_vibrato(cycle_times, cycle_extents, start_times=None):
    """
    Global descriptive statistics of the half-cycles of a vibrato segment.

    2.2.0: standard deviations are sample values (ddof = 1), as in
    :func:`compute_cv`, so SD / mean equals the reported CV. ``jitter`` is a
    cycle-to-cycle measure (see :func:`half_cycle_duration_jitter`, a
    fraction; ``jitter_percent`` is the same in percent). The value that
    2.0.x-2.1.x returned as ``jitter`` was the coefficient of variation of
    the half-cycle durations; it is returned as ``cv_cycle_time_percent``
    (percent, sample SD).
    """
    cycle_times = _as_float_array(cycle_times)
    cycle_extents = _as_float_array(cycle_extents)
    if start_times is not None:
        start_times = _as_float_array(start_times)
        if start_times.size != cycle_times.size:
            start_times = None

    valid = np.isfinite(cycle_times) & (cycle_times > 0) & np.isfinite(cycle_extents)
    cycle_times = cycle_times[valid]
    cycle_extents = cycle_extents[valid]
    if start_times is not None:
        start_times = start_times[valid]

    if len(cycle_times) == 0 or len(cycle_extents) == 0:
        return {
            "mean_rate": np.nan,
            "stdev_rate": np.nan,
            "median_rate": np.nan,
            "mean_extent": np.nan,
            "stdev_extent": np.nan,
            "median_extent": np.nan,
            "jitter": np.nan,
            "jitter_percent": np.nan,
            "cv_cycle_time_percent": np.nan,
            "mean_rfc": np.nan,
            "stdev_rfc": np.nan,
            "median_rfc": np.nan
        }

    vibrato_rates = 1.0 / (2.0 * cycle_times)
    rfc = (2.0 * cycle_extents) / cycle_times

    mean_cycle_time = float(np.mean(cycle_times))
    sd_cycle_time = _sample_sd(cycle_times)
    cv_cycle_time = (100.0 * sd_cycle_time / mean_cycle_time
                     if np.isfinite(sd_cycle_time) and mean_cycle_time > 0 else np.nan)
    jitter = half_cycle_duration_jitter(cycle_times, start_times)

    return {
        "mean_rate": np.nanmean(vibrato_rates),
        "stdev_rate": _sample_sd(vibrato_rates),
        "median_rate": np.nanmedian(vibrato_rates),
        "mean_extent": np.nanmean(cycle_extents),
        "stdev_extent": _sample_sd(cycle_extents),
        "median_extent": np.nanmedian(cycle_extents),
        "jitter": jitter,
        "jitter_percent": 100.0 * jitter if np.isfinite(jitter) else np.nan,
        "cv_cycle_time_percent": cv_cycle_time,
        "mean_rfc": np.nanmean(rfc),
        "stdev_rfc": _sample_sd(rfc),
        "median_rfc": np.nanmedian(rfc)
    }


def create_vibrato_dataframe(cycle_params):
    """
    Create a pandas DataFrame from the list of per-cycle dictionaries.
    """
    return pd.DataFrame(cycle_params)


def smooth_vibrato_parameters(df, window_size=3):
    """
    Smooth numeric vibrato parameters with a centered rolling window.
    """
    df_numeric = df.select_dtypes(include=[np.number])
    if df_numeric.empty:
        return df_numeric
    return df_numeric.rolling(window=int(window_size), center=True, min_periods=1).agg(["mean", "std"])