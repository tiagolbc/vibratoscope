"""Extremum timing on the low-passed raw contour and complete-cycle measurements.

Author: Tiago Lima Bicalho Cruz

Cycle model of VibratoScope 2.2.0. It replaces the 2.1.x model (port of
VibratoScope Web 0.9.9, developed with Peter Pabon), which switched between
band-pass "detection" times and raw quartic-fit times with three decision
rules (5 % asymmetry threshold, split extremum, flat extremum). Those rules
mixed two timing sources inside one region and could be triggered by noise
(audit 2.2.0, defects 5 to 8). The model now has one definition, without
mode switches:

1. Extrema are found and labelled on the band-passed detection contour by
   :func:`core.detect_vibrato_cycles` (unchanged).
2. Each extremum is located on the *timing contour*: the raw cents contour
   after a zero-phase 20 Hz low-pass (the same band as regularity.py). This
   contour keeps the harmonics of the vibrato waveform, so rise/fall
   asymmetry and cycle-to-cycle timing are not smoothed by the 3-9 Hz
   detection band, and it has no long start/end transient.
3. The extremum time is taken from chord midpoints: the midpoint of the two
   crossings of a level placed 8 % and 16 % of the local peak-to-trough
   excursion inside the extremum, extrapolated linearly to the apex. For a
   single smooth extremum this is its time (also when it is skewed); for a
   flat or double extremum it is the centre of the lobe, so the time does
   not alternate between two nearly equal local extrema.
4. The extremum level is read on the unfiltered contour at the apex of
   the timing contour (for a double extremum, the deeper of the two).
5. Half-cycles that cross an unsupported F0 gap longer than 20 ms, or whose
   peak level does not exceed the trough level, are rejected.
6. Complete cycles are measured between same-kind extrema (rate,
   half-extent, ascending and descending durations, amplitude and duration
   asymmetry, detrended contour skewness and mean absolute deviation).

``preserve_shape`` is now only a description (the contour is asymmetric:
absolute value of the median signed amplitude or duration asymmetry above
5 % over at least 8 complete cycles); it no longer changes the computation.

Complete-cycle windows advance by one half-cycle and therefore overlap.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt

from utils import interpolate_local_quadratic

GAP_LIMIT_S = 0.020
SHAPE_ASYMMETRY_THRESHOLD_PERCENT = 5.0
SHAPE_MIN_FULL_CYCLES = 8
RAW_SEARCH_LIMIT_S = 0.055
TIMING_LOWPASS_HZ = 20.0
TIMING_LOWPASS_ORDER = 4
# Levels (fractions of the local peak-to-trough excursion) of the two chords
# whose midpoints are extrapolated to the apex of the extremum.
CHORD_LEVEL_FRACTIONS = (0.08, 0.16)
TIMING_UPSAMPLE = 4
SHAPE_UPSAMPLE = 4


def _median_step(times: np.ndarray) -> float:
    d = np.diff(times)
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else np.nan


def local_measurement_extremum_index(values, center, kind, radius=2):
    """Index of the largest (peak) or smallest (trough) finite value within radius."""
    values = np.asarray(values, dtype=float)
    n = values.size
    lo = max(0, int(center) - int(radius))
    hi = min(n - 1, int(center) + int(radius))
    best = int(center)
    best_val = values[best] if 0 <= best < n else np.nan
    for i in range(lo, hi + 1):
        v = values[i]
        if not np.isfinite(v):
            continue
        if not np.isfinite(best_val):
            best, best_val = i, v
        elif (kind == "peak" and v > best_val) or (kind == "trough" and v < best_val):
            best, best_val = i, v
    return best


def precise_raw_extremum(times, y, index, kind):
    """Five-point quartic fit around ``index``; returns (time, value) or None.

    The quartic through samples index-2 .. index+2 is expressed in the
    normalized coordinate u (sample units). Its stationary point is found by
    Newton iteration and accepted only within one sample of ``index`` and
    with curvature of the sign expected for ``kind``.
    """
    y = np.asarray(y, dtype=float)
    times = np.asarray(times, dtype=float)
    n = y.size
    if index < 2 or index >= n - 2:
        return None
    a, b, c, d, e = y[index - 2:index + 3]
    if not np.all(np.isfinite([a, b, c, d, e])):
        return None
    c1 = (a - 8 * b + 8 * d - e) / 12.0
    c2 = (-a + 16 * b - 30 * c + 16 * d - e) / 24.0
    c3 = (-a + 2 * b - 2 * d + e) / 12.0
    c4 = (a - 4 * b + 6 * c - 4 * d + e) / 24.0
    u = 0.0
    for _ in range(6):
        first = c1 + u * (2 * c2 + u * (3 * c3 + u * 4 * c4))
        second = 2 * c2 + u * (6 * c3 + u * 12 * c4)
        if abs(second) < 1e-12:
            return None
        nxt = u - first / second
        if not np.isfinite(nxt) or abs(nxt) > 1:
            return None
        if abs(nxt - u) < 1e-10:
            u = nxt
            break
        u = nxt
    curve = 2 * c2 + u * (6 * c3 + u * 12 * c4)
    if (kind == "peak" and curve >= 0) or (kind == "trough" and curve <= 0):
        return None
    dt = (times[index + 1] - times[index - 1]) / 2.0
    return float(times[index] + u * dt), float(c + u * (c1 + u * (c2 + u * (c3 + u * c4))))


def is_split_extremum(raw, center, kind, radius, dt, spacing):
    """True when two separated local extrema of nearly equal level compete."""
    raw = np.asarray(raw, dtype=float)
    sgn = 1.0 if kind == "peak" else -1.0
    lo = max(1, int(center) - int(radius))
    hi = min(raw.size - 2, int(center) + int(radius))
    cand = []
    for i in range(lo, hi + 1):
        v, vl, vr = raw[i], raw[i - 1], raw[i + 1]
        if not (np.isfinite(v) and np.isfinite(vl) and np.isfinite(vr)):
            continue
        if sgn * (v - vl) > 0 and sgn * (v - vr) >= 0:
            cand.append(i)
    if len(cand) < 2:
        return False
    cand.sort(key=lambda i: -sgn * raw[i])
    a = cand[0]
    best = raw[a]
    for b in cand[1:]:
        if not (abs(b - a) * dt >= 0.2 * spacing):
            continue
        seg = raw[min(a, b):max(a, b) + 1]
        seg = seg[np.isfinite(seg)]
        dip = float(np.min(seg)) if sgn > 0 else float(np.max(seg))
        depth = abs(best - dip)
        if depth >= 0.5 and abs(best - raw[b]) <= 0.35 * depth:
            return True
    return False


def _contiguous_runs(times, values):
    """(start, stop) index pairs of runs of finite samples on an unbroken time grid."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    step = _median_step(times)
    ok = np.isfinite(times) & np.isfinite(values)
    runs, start = [], None
    for i in range(times.size):
        broken = (i > 0 and np.isfinite(step) and (times[i] - times[i - 1]) > 1.5 * step)
        if start is not None and (not ok[i] or broken):
            runs.append((start, i))
            start = None
        if ok[i] and start is None:
            start = i
    if start is not None:
        runs.append((start, times.size))
    return runs


def timing_contour(times, raw, cutoff_hz=TIMING_LOWPASS_HZ, order=TIMING_LOWPASS_ORDER):
    """Zero-phase low-pass of the raw contour used to time the extrema.

    Each run of finite samples on an unbroken time grid is filtered
    separately; missing samples stay missing. Runs too short to filter and
    grids whose Nyquist frequency is close to the cutoff are returned
    unfiltered.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    out = np.full(raw.shape, np.nan, dtype=float)
    step = _median_step(times)
    if not (np.isfinite(step) and step > 0):
        return raw.copy()
    fs = 1.0 / step
    design = cutoff_hz < 0.45 * fs
    if design:
        b, a = butter(int(order), float(cutoff_hz) / (0.5 * fs), btype="low")
        min_len = 3 * (max(len(a), len(b)) - 1)
    for lo, hi in _contiguous_runs(times, raw):
        seg = raw[lo:hi]
        if design and seg.size > min_len + 1:
            out[lo:hi] = filtfilt(b, a, seg, padlen=min(seg.size - 1, max(min_len, int(round(0.3 * fs)))))
        else:
            out[lo:hi] = seg
    return out


def _fine_contour(times, values, factor=TIMING_UPSAMPLE):
    """Cubic-spline upsampling of each contiguous run; runs are separated by one NaN."""
    ft, fy = [], []
    for lo, hi in _contiguous_runs(times, values):
        t, y = times[lo:hi], values[lo:hi]
        if t.size >= 4:
            tt = np.linspace(t[0], t[-1], (t.size - 1) * int(factor) + 1)
            yy = CubicSpline(t, y)(tt)
        else:
            tt, yy = t, y
        ft += [tt, [tt[-1]]]
        fy += [yy, [np.nan]]
    if not ft:
        return np.array([]), np.array([])
    return np.concatenate(ft), np.concatenate(fy)


def _level_crossing(ft, fy, level, sgn, t_from, t_to):
    """Time at which sgn * (contour - level) first becomes >= 0 going from t_from to t_to.

    Returns None when the path contains a missing sample or no crossing.
    """
    lo, hi = (t_from, t_to) if t_from <= t_to else (t_to, t_from)
    i0 = int(np.searchsorted(ft, lo, side="left"))
    i1 = int(np.searchsorted(ft, hi, side="right"))
    if i1 - i0 < 2:
        return None
    t = ft[i0:i1]
    d = sgn * (fy[i0:i1] - level)
    if not np.all(np.isfinite(d)):
        return None
    if t_from > t_to:
        t, d = t[::-1], d[::-1]
    inside = np.flatnonzero(d >= 0)
    if inside.size == 0 or inside[0] == 0:
        return None
    k = int(inside[0])
    frac = -d[k - 1] / (d[k] - d[k - 1])
    return float(t[k - 1] + frac * (t[k] - t[k - 1]))


def locate_extrema(times, raw, indices, kinds, detection_times,
                   level_fractions=CHORD_LEVEL_FRACTIONS):
    """Extremum times and levels of the 2.2.0 cycle model.

    The chord midpoint moves linearly with the chord level when an extremum
    is skewed (to first order) or is a corner, so the midpoints at the two
    levels are extrapolated linearly to level zero, the apex.

    Returns a list of dicts with keys index (sample of the timing-contour
    extremum), time (extrapolated chord midpoint), value (raw level at the
    apex of the timing contour),
    available (False when the timing contour has no usable extremum there
    and the detection time is kept) and split (two competing local extrema
    in the timing contour; informative only).
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    det_t = np.asarray(detection_times, dtype=float)
    tim = timing_contour(times, raw)
    ft, fy = _fine_contour(times, tim)
    dt = _median_step(times)
    m = len(indices)
    loc = []
    for i in range(m):
        t_det = float(det_t[i])
        left = t_det - float(det_t[i - 1]) if i > 0 else np.inf
        right = float(det_t[i + 1]) - t_det if i + 1 < m else np.inf
        spacing = min(left, right)
        radius = max(1, int(np.floor(min(RAW_SEARCH_LIMIT_S, 0.45 * spacing) / dt)))
        idx = local_measurement_extremum_index(tim, int(indices[i]), kinds[i], radius)
        fit = precise_raw_extremum(times, tim, idx, kinds[i])
        split = fit is not None and is_split_extremum(tim, int(indices[i]), kinds[i], radius, dt, spacing)
        loc.append({"index": idx, "time": fit[0] if fit else t_det, "level": fit[1] if fit else np.nan,
                    "available": fit is not None, "split": bool(split)})
    out = []
    for i, e in enumerate(loc):
        time = e["time"]
        if e["available"]:
            sgn = 1.0 if kinds[i] == "peak" else -1.0
            neigh = [abs(e["level"] - loc[j]["level"]) for j in (i - 1, i + 1)
                     if 0 <= j < m and loc[j]["available"]]
            if neigh:
                excursion = float(np.mean(neigh))
                span = [abs(loc[j]["time"] - e["time"]) for j in (i - 1, i + 1) if 0 <= j < m]
                t_left = loc[i - 1]["time"] if i > 0 else e["time"] - span[0]
                t_right = loc[i + 1]["time"] if i + 1 < m else e["time"] + span[0]
                mids = []
                for frac in level_fractions:
                    level = e["level"] - sgn * frac * excursion
                    c1 = _level_crossing(ft, fy, level, sgn, t_left, e["time"])
                    c2 = _level_crossing(ft, fy, level, sgn, t_right, e["time"])
                    if c1 is not None and c2 is not None and c2 > c1:
                        mids.append(0.5 * (c1 + c2))
                if len(mids) == len(level_fractions):
                    if len(mids) == 2:
                        f1, f2 = level_fractions
                        time = mids[0] - f1 * (mids[1] - mids[0]) / (f2 - f1)
                    else:
                        time = mids[0]
        # Level: raw contour at the apex of the timing contour (not at the
        # chord time, which for a double extremum is the shallower centre).
        value = np.nan
        if e["available"]:
            j = int(e["index"])
            if np.isfinite(raw[j]):
                value = interpolate_local_quadratic(times, raw, j, e["time"])
        out.append({"index": e["index"], "time": float(time), "value": float(value),
                    "available": bool(e["available"] and np.isfinite(value)), "split": e["split"]})
    return out


def half_cycle_supported(times, raw, i1, i2, gap_limit_s=GAP_LIMIT_S):
    """False when the contour between i1 and i2 has a gap longer than the limit.

    A gap is a run of missing raw values or (2.2.0) a hole in the time axis,
    which is how an unvoiced stretch appears after the caller has dropped
    the missing frames.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    step = _median_step(times)
    step = 0.0 if not np.isfinite(step) else step
    lo, hi = sorted((int(i1), int(i2)))
    missing_start = -1
    for j in range(lo, hi + 1):
        if j > lo and (times[j] - times[j - 1]) - step > gap_limit_s + 1e-9:
            return False
        if not np.isfinite(raw[j]):
            if missing_start < 0:
                missing_start = j
            if times[j] - times[missing_start] + step > gap_limit_s + 1e-9:
                return False
        else:
            missing_start = -1
    return True


def cycle_shape_statistics(a, b, times, values):
    """Shape of one complete cycle formed by consecutive half-cycles a and b.

    a and b are dicts with t1, t2, v1, v2, kind1. The contour is detrended by
    the secant through the two same-kind endpoints; the centre is the
    time-weighted mean of the detrended piecewise-linear contour.
    """
    unavailable = {"upper_extent_cents": np.nan, "lower_extent_cents": np.nan,
                   "amplitude_asymmetry_percent": np.nan, "contour_skewness": np.nan,
                   "mean_absolute_deviation_cents": np.nan, "shape_support_fraction": 0.0}
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    start, end = a["t1"], b["t2"]
    T = end - start
    if not (T > 0) or times.size == 0:
        return unavailable
    first = int(np.searchsorted(times, start, side="right"))
    last = int(np.searchsorted(times, end, side="left"))
    slope = (b["v2"] - a["v1"]) / T
    xy = [(start, a["v1"])]
    previous = first - 1 if first > 0 else 0
    max_gap = 0.0
    for j in range(first, last):
        if np.isfinite(values[j]):
            max_gap = max(max_gap, times[j] - times[previous])
            xy.append((times[j], values[j]))
            previous = j
    max_gap = max(max_gap, end - times[previous])
    xy.append((end, b["v2"]))
    support = len(xy) / max(1, last - first + 2)
    if max_gap > GAP_LIMIT_S + 1e-9 or support < 0.9 or len(xy) < 5:
        out = dict(unavailable)
        out["shape_support_fraction"] = support
        return out
    tt = np.array([p[0] for p in xy])
    zz = np.array([p[1] for p in xy]) - slope * (tt - start)
    # 2.2.0: the integrals below are exact for a piecewise-linear contour.
    # Straight lines between 100 Hz samples cut the curved parts of a cycle
    # (mean absolute deviation of a sinusoid 1 % low), so the contour is
    # first densified with a cubic spline through the same points.
    keep = np.concatenate([[True], (tt[1:-1] - start > 1e-6) & (end - tt[1:-1] > 1e-6), [True]])
    if SHAPE_UPSAMPLE > 1 and np.sum(keep) >= 5:
        fine = np.linspace(start, end, (int(np.sum(keep)) - 1) * int(SHAPE_UPSAMPLE) + 1)
        zz = CubicSpline(tt[keep], zz[keep])(fine)
        tt = fine
    dts = np.diff(tt)
    center = float(np.sum(dts * (zz[1:] + zz[:-1]) / 2.0) / T)
    end_level = (a["v1"] + (b["v2"] - slope * T)) / 2.0
    middle = (a["v2"] + b["v1"]) / 2.0 - slope * (a["t2"] - start)
    if a["kind1"] == "peak":
        upper, lower = end_level - center, center - middle
    else:
        upper, lower = middle - center, center - end_level
    if not (upper > 0 and lower > 0):
        out = dict(unavailable)
        out["shape_support_fraction"] = support
        return out
    x = zz[:-1] - center
    y = zz[1:] - center
    m2 = float(np.sum(dts * (x * x + x * y + y * y) / 3.0)) / T
    m3 = float(np.sum(dts * (x ** 3 + x * x * y + x * y * y + y ** 3) / 4.0)) / T
    cross = x * y < 0
    denom = np.where(cross, 2.0 * (np.abs(x) + np.abs(y)), 1.0)
    mad_terms = np.where(cross, dts * (x * x + y * y) / denom, dts * (np.abs(x) + np.abs(y)) / 2.0)
    mad = float(np.sum(mad_terms)) / T
    return {"upper_extent_cents": float(upper), "lower_extent_cents": float(lower),
            "amplitude_asymmetry_percent": float(100.0 * (upper - lower) / (upper + lower)),
            "contour_skewness": float(m3 / m2 ** 1.5) if m2 > 1e-12 else np.nan,
            "mean_absolute_deviation_cents": mad, "shape_support_fraction": float(support)}


def full_cycle_measurements(half_cycles: Sequence[Dict], times, raw) -> List[Dict]:
    """Complete-cycle windows from contiguous half-cycles of opposite direction.

    Each half-cycle dict needs t1, t2, v1, v2, kind1, kind2, half_extent_cents.
    """
    full = []
    for i in range(len(half_cycles) - 1):
        a, b = half_cycles[i], half_cycles[i + 1]
        if a["kind2"] != b["kind1"] or a["kind1"] != b["kind2"] or abs(a["t2"] - b["t1"]) > 1e-6:
            continue
        duration = b["t2"] - a["t1"]
        if not (duration > 0):
            continue
        rising = a if a["kind1"] == "trough" else b
        falling = a if a["kind1"] == "peak" else b
        up = rising["t2"] - rising["t1"]
        down = falling["t2"] - falling["t1"]
        c = {"start_time_s": a["t1"], "end_time_s": b["t2"], "center_time_s": 0.5 * (a["t1"] + b["t2"]),
             "period_s": duration, "rate_hz": 1.0 / duration,
             "half_extent_cents": 0.5 * (a["half_extent_cents"] + b["half_extent_cents"]),
             "full_extent_cents": a["half_extent_cents"] + b["half_extent_cents"],
             "anchor_kind": a["kind1"], "ascending_duration_s": up, "descending_duration_s": down,
             "duration_asymmetry_percent": 100.0 * (up - down) / duration,
             "first_half_cycle": i, "second_half_cycle": i + 1}
        c.update(cycle_shape_statistics(a, b, times, raw))
        full.append(c)
    return full


def shape_adaptive_extrema(times, raw, indices, kinds, detection_times, detection_values):
    """Extremum times and levels of the 2.2.0 cycle model (see module docstring).

    Parameters
    ----------
    times, raw : arrays on the analysis grid (raw cents may contain NaN).
    indices, kinds : detection extrema (integer indices, 'peak'/'trough').
    detection_times : refined times of the detection-contour extrema; used
        only where the timing contour has no usable extremum.
    detection_values : raw cents read at the detection times (same fallback).

    Returns
    -------
    dict with times, values, pair_valid (bool per consecutive pair),
    preserve_shape (descriptive only: the contour is asymmetric),
    median_amplitude_asymmetry_percent, median_duration_asymmetry_percent
    (signed medians over the complete cycles), median_abs_* (medians of the
    absolute values), n_probe_cycles, n_split_extrema, n_flat_extrema
    (always 0; the flat-extremum rule was removed in 2.2.0) and
    n_fallback_extrema.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    kinds = list(kinds)
    det_t = np.asarray(detection_times, dtype=float)
    det_v = np.asarray(detection_values, dtype=float)
    events = locate_extrema(times, raw, indices, kinds, det_t)
    m = len(kinds)
    out_t = np.array([e["time"] if e["available"] else det_t[i] for i, e in enumerate(events)], dtype=float)
    out_v = np.array([e["value"] if e["available"] else det_v[i] for i, e in enumerate(events)], dtype=float)
    idx_for_gap = [e["index"] for e in events]

    pair_valid = np.zeros(max(0, m - 1), dtype=bool)
    for i in range(m - 1):
        if kinds[i] == kinds[i + 1]:
            continue
        v1, v2 = out_v[i], out_v[i + 1]
        if not (np.isfinite(v1) and np.isfinite(v2)):
            continue
        if (kinds[i] == "peak" and v1 <= v2) or (kinds[i] == "trough" and v2 <= v1):
            continue
        if not (out_t[i + 1] > out_t[i]):
            continue
        if not half_cycle_supported(times, raw, idx_for_gap[i], idx_for_gap[i + 1]):
            continue
        pair_valid[i] = True

    # Shape description from the complete cycles of the accepted half-cycles.
    hc = [{"t1": out_t[i], "t2": out_t[i + 1], "v1": out_v[i], "v2": out_v[i + 1],
           "kind1": kinds[i], "kind2": kinds[i + 1], "half_extent_cents": 0.5 * abs(out_v[i + 1] - out_v[i])}
          for i in range(m - 1) if pair_valid[i]]
    probe = full_cycle_measurements(hc, times, raw)

    def _median(key, absolute):
        v = np.array([c[key] for c in probe], dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan
        return float(np.median(np.abs(v) if absolute else v))

    amp_med, dur_med = _median("amplitude_asymmetry_percent", False), _median("duration_asymmetry_percent", False)
    # A real asymmetry has a constant sign, so the signed median is used:
    # noise scatters the per-cycle values around zero and leaves it near zero,
    # whereas the median of the absolute values grows with the noise.
    preserve = len(probe) >= SHAPE_MIN_FULL_CYCLES and (
        (np.isfinite(amp_med) and abs(amp_med) > SHAPE_ASYMMETRY_THRESHOLD_PERCENT)
        or (np.isfinite(dur_med) and abs(dur_med) > SHAPE_ASYMMETRY_THRESHOLD_PERCENT))

    # Keep times strictly increasing for downstream differencing; pairs that
    # violate the order are already marked invalid above.
    for i in range(1, m):
        if not (out_t[i] > out_t[i - 1]):
            out_t[i] = max(det_t[i], np.nextafter(out_t[i - 1], np.inf))

    return {"times": out_t, "values": out_v, "pair_valid": pair_valid,
            "preserve_shape": bool(preserve),
            "median_amplitude_asymmetry_percent": amp_med,
            "median_duration_asymmetry_percent": dur_med,
            "median_abs_amplitude_asymmetry_percent": _median("amplitude_asymmetry_percent", True),
            "median_abs_duration_asymmetry_percent": _median("duration_asymmetry_percent", True),
            "n_probe_cycles": len(probe),
            "n_split_extrema": int(sum(1 for e in events if e.get("split"))),
            "n_flat_extrema": 0,
            "n_fallback_extrema": int(sum(1 for e in events if not e["available"])),
            "timing_model": "lowpass20_chord_midpoint (2.2.0)"}


def half_cycles_from_params(cycle_params: Sequence[Dict], kinds_by_index: Optional[Dict[int, str]] = None):
    """Convert core.compute_cycle_parameters output to the half-cycle form used here."""
    hc = []
    for cp in cycle_params:
        t1 = float(cp.get("extrema_time_1_s", np.nan))
        t2 = float(cp.get("extrema_time_2_s", np.nan))
        v1 = float(cp.get("extrema_value_1_cents", np.nan))
        v2 = float(cp.get("extrema_value_2_cents", np.nan))
        k1 = cp.get("extrema_kind_1")
        k2 = cp.get("extrema_kind_2")
        if k1 is None or k2 is None:
            if not (np.isfinite(v1) and np.isfinite(v2)) or v1 == v2:
                continue
            k1, k2 = ("peak", "trough") if v1 > v2 else ("trough", "peak")
        hc.append({"t1": t1, "t2": t2, "v1": v1, "v2": v2, "kind1": k1, "kind2": k2,
                   "half_extent_cents": float(cp.get("half_extent_cents", np.nan))})
    return hc


def _region_key(c):
    return (c.get("File_Name"), c.get("Region_Start"), c.get("Region_End"))


def _same_anchor_runs(full, anchor):
    """Runs of consecutive, non-overlapping complete cycles with the same anchor.

    Two windows belong to the same run only when the second starts where the
    first ends and both come from the same region. Windows separated by a
    rejected half-cycle, an F0 gap or a region boundary are not neighbours
    and must not be differenced (2.2.0).
    """
    runs, cur = [], []
    for c in full:
        if c.get("anchor_kind") != anchor:
            continue
        if (cur and _region_key(c) == _region_key(cur[-1])
                and abs(c.get("start_time_s", np.nan) - cur[-1].get("end_time_s", np.nan)) <= 1e-6):
            cur.append(c)
        else:
            if cur:
                runs.append(cur)
            cur = [c]
    if cur:
        runs.append(cur)
    return runs


def _anchor_terms(full, key, anchor):
    """Per-anchor series mean and the perturbation terms taken inside runs."""
    values, d1, rap, ppq, ddp = [], [], [], [], []
    for run in _same_anchor_runs(full, anchor):
        x = np.array([c.get(key, np.nan) for c in run], dtype=float)
        if not np.all(np.isfinite(x)):
            # A missing value breaks adjacency: use the finite stretches.
            parts = np.split(x, np.flatnonzero(~np.isfinite(x)))
            parts = [q[np.isfinite(q)] for q in parts]
        else:
            parts = [x]
        for q in parts:
            values.extend(q.tolist())
            d1.extend(np.abs(np.diff(q)).tolist())
            for i in range(1, q.size - 1):
                rap.append(abs(q[i] - np.mean(q[i - 1:i + 2])))
                ddp.append(abs((q[i] - q[i - 1]) - (q[i + 1] - q[i])))
            for i in range(2, q.size - 2):
                ppq.append(abs(q[i] - np.mean(q[i - 2:i + 3])))
    mean = float(np.mean(values)) if values else np.nan
    return mean, d1, rap, ppq, ddp


def _same_anchor_perturbation(full, key):
    """Mean of the local perturbation computed separately for peak- and trough-anchored windows.

    Same-anchor windows are consecutive non-overlapping cycles, so the
    perturbation is not inflated by the alternation of rising and falling
    half-cycle durations in asymmetric but periodic contours. Only
    neighbouring cycles (see :func:`_same_anchor_runs`) are differenced.
    """
    vals = []
    for anchor in ("peak", "trough"):
        mean, d1, _, _, _ = _anchor_terms(full, key, anchor)
        if d1 and np.isfinite(mean) and mean != 0:
            vals.append(100.0 * float(np.mean(d1)) / abs(mean))
    return float(np.mean(vals)) if vals else np.nan


def full_cycle_jitter_metrics(full: Sequence[Dict]) -> Dict[str, float]:
    """Period perturbation of complete cycles (2.2.0).

    Same keys and definitions as :func:`core.compute_jitter_metrics`
    (local, absolute, RAP, PPQ5, DDP), but computed on complete-cycle
    periods between same-kind extrema, separately for peak- and
    trough-anchored cycles and only between neighbouring cycles, then
    averaged over the two anchors. A periodic vibrato with unequal rise and
    fall durations therefore has zero jitter, which is not the case for a
    series of doubled half-cycle durations.
    """
    acc = {"jitter_local_percent": [], "jitter_local_abs_ms": [], "jitter_rap_percent": [],
           "jitter_ppq5_percent": [], "jitter_ddp_percent": []}
    for anchor in ("peak", "trough"):
        mean, d1, rap, ppq, ddp = _anchor_terms(full, "period_s", anchor)
        if not (np.isfinite(mean) and mean > 0):
            continue
        if d1:
            acc["jitter_local_percent"].append(100.0 * np.mean(d1) / mean)
            acc["jitter_local_abs_ms"].append(1000.0 * np.mean(d1))
        if rap:
            acc["jitter_rap_percent"].append(100.0 * np.mean(rap) / mean)
            acc["jitter_ddp_percent"].append(100.0 * np.mean(ddp) / mean)
        if ppq:
            acc["jitter_ppq5_percent"].append(100.0 * np.mean(ppq) / mean)
    return {k: (float(np.mean(v)) if v else np.nan) for k, v in acc.items()}


def _within_region_sd(full, key):
    """Sample SD of ``key`` pooled within regions (between-region differences excluded)."""
    groups: Dict[object, list] = {}
    for c in full:
        v = c.get(key, np.nan)
        if np.isfinite(v):
            groups.setdefault(_region_key(c), []).append(float(v))
    ss = sum(float(np.sum((np.asarray(g) - np.mean(g)) ** 2)) for g in groups.values())
    dof = sum(len(g) - 1 for g in groups.values())
    return float(np.sqrt(ss / dof)) if dof >= 1 else np.nan


def summarize_full_cycles(full: Sequence[Dict]) -> Dict[str, float]:
    """Summary of complete-cycle windows (rate, extent, variability and shape).

    When the windows of several regions are pooled (they carry Region_Start
    and Region_End), SD and CV are within-region values: the variance is
    pooled over regions, so a difference in mean rate or extent between two
    regions is not reported as cycle variability. With one region this is
    the ordinary sample SD (ddof = 1).
    """
    def arr(key):
        return np.array([c.get(key, np.nan) for c in full], dtype=float)

    def nanmean(key):
        a = arr(key)
        a = a[np.isfinite(a)]
        return float(np.mean(a)) if a.size else np.nan

    def cv(key):
        sd, mean = _within_region_sd(full, key), nanmean(key)
        return float(100.0 * sd / abs(mean)) if np.isfinite(sd) and np.isfinite(mean) and mean != 0 else np.nan

    mad = nanmean("mean_absolute_deviation_cents")
    return {
        "FullCycle_Windows": int(len(full)),
        "FullCycle_Rate_Hz": nanmean("rate_hz"),
        # 2.2.0: reciprocal of the mean period (cycles per second). The mean of
        # the per-cycle rates (FullCycle_Rate_Hz) exceeds it by about CV^2 when
        # the periods vary, for example +0.45 % at a rate CV of 6.7 %.
        "FullCycle_Rate_FromMeanPeriod_Hz": (1.0 / nanmean("period_s")) if np.isfinite(nanmean("period_s")) and nanmean("period_s") > 0 else np.nan,
        "FullCycle_Rate_SD_Hz": _within_region_sd(full, "rate_hz"),
        "FullCycle_Rate_CV_percent": cv("rate_hz"),
        "FullCycle_HalfExtent_cents": nanmean("half_extent_cents"),
        "FullCycle_HalfExtent_SD_cents": _within_region_sd(full, "half_extent_cents"),
        "FullCycle_HalfExtent_CV_percent": cv("half_extent_cents"),
        "FullCycle_Period_Jitter_SameAnchor_percent": _same_anchor_perturbation(full, "period_s"),
        "FullCycle_Extent_Shimmer_SameAnchor_percent": _same_anchor_perturbation(full, "full_extent_cents"),
        "Shape_Upper_Extent_cents": nanmean("upper_extent_cents"),
        "Shape_Lower_Extent_cents": nanmean("lower_extent_cents"),
        "Shape_Amplitude_Asymmetry_percent": nanmean("amplitude_asymmetry_percent"),
        "Shape_Duration_Asymmetry_percent": nanmean("duration_asymmetry_percent"),
        "Shape_Ascending_Duration_s": nanmean("ascending_duration_s"),
        "Shape_Descending_Duration_s": nanmean("descending_duration_s"),
        "Shape_Contour_Skewness": nanmean("contour_skewness"),
        # "MAD" here is the mean (not median) absolute deviation of the
        # detrended cycle contour; the second key spells it out.
        "Shape_Cycle_MAD_cents": mad,
        "Shape_Cycle_MeanAbsDeviation_cents": mad,
        "Shape_Supported_Windows": int(np.sum(np.isfinite(arr("upper_extent_cents")))),
    }


CODEBOOK_STABLE_ERROR_PERCENT = 5.0


def shape_codebook(times, cents, full_cycles, n_points=64, n_harmonics=4) -> Dict[str, object]:
    """Cycle-shape codebook (port of VibratoScope Web 0.9.9).

    Each complete cycle is resampled at ``n_points`` + 1 points, detrended
    by the line through its endpoints, and described by harmonics 1-4 of
    that contour. The harmonics are rotated so that the fundamental has
    zero phase and scaled to unit norm, so distances are RMS shape
    differences independent of extent and timing. Peak- and trough-anchored
    windows are coded separately. A one-shape model (k = 1) and a two-shape
    model (k = 2, Lloyd iterations from two initializations) are compared:

    * k1 error < 5 %: single repeated shape;
    * k2 gain >= 40 % and transition entropy <= 0.3 bit: two shapes,
      predictable order;
    * k2 gain >= 60 %: two shapes, unpredictable order;
    * otherwise: variable shape.

    The thresholds are those of the web version and are descriptive.
    """
    out = {"Shape_Codebook_Cycles": 0, "Shape_Codebook_K1_Error_percent": np.nan,
           "Shape_Codebook_K2_Error_percent": np.nan, "Shape_Codebook_K2_Gain_percent": np.nan,
           "Shape_Codebook_K2_Transition_Entropy_bits": np.nan,
           "Shape_Codebook_Pattern": "insufficient cycles"}
    times = np.asarray(times, dtype=float)
    cents = np.asarray(cents, dtype=float)
    if times.size < 2 or len(full_cycles) < 8:
        return out
    groups: Dict[str, list] = {}
    k = np.arange(n_points)
    for c in full_cycles:
        T = c["end_time_s"] - c["start_time_s"]
        if not T > 0:
            continue
        tt = c["start_time_s"] + T * np.arange(n_points + 1) / n_points
        if tt[0] < times[0] or tt[-1] > times[-1]:
            continue
        v = np.interp(tt, times, cents)
        # Reject windows that interpolate across missing samples.
        j = np.searchsorted(times, tt).clip(1, times.size - 1)
        if not (np.all(np.isfinite(cents[j])) and np.all(np.isfinite(cents[j - 1]))):
            continue
        d = v[:n_points] - v[0] - (v[n_points] - v[0]) * k / n_points
        re = np.array([np.sum(d * np.cos(2 * np.pi * h * k / n_points)) for h in range(1, n_harmonics + 1)])
        im = np.array([-np.sum(d * np.sin(2 * np.pi * h * k / n_points)) for h in range(1, n_harmonics + 1)])
        phi = np.arctan2(im[0], re[0])
        vec = []
        for h in range(1, n_harmonics + 1):
            cr, ci = np.cos(-h * phi), np.sin(-h * phi)
            vec += [re[h - 1] * cr - im[h - 1] * ci, re[h - 1] * ci + im[h - 1] * cr]
        vec = np.asarray(vec)
        nrm = np.sqrt(np.sum(vec ** 2))
        if not nrm > 1e-6:
            continue
        groups.setdefault(c.get("anchor_kind") or "all", []).append(vec / nrm)

    def lloyd(V, lab):
        lab = lab.copy()
        for _ in range(60):
            if not (np.any(lab == 0) and np.any(lab == 1)):
                return None
            C = [V[lab == j].mean(axis=0) for j in (0, 1)]
            new = np.where(np.sum((V - C[0]) ** 2, 1) <= np.sum((V - C[1]) ** 2, 1), 0, 1)
            if np.array_equal(new, lab):
                err = np.sqrt(np.mean([np.sum((V[i] - C[lab[i]]) ** 2) for i in range(len(V))]))
                return lab, err
            lab = new
        return None

    e1, e2, H, n = [], [], [], 0
    for V in groups.values():
        if len(V) < 4:
            continue
        V = np.asarray(V)
        n += len(V)
        C = V.mean(axis=0)
        dc = np.sum((V - C) ** 2, axis=1)
        e1.append(np.sqrt(np.mean(dc)))
        far = int(np.argmax(dc))
        far2 = int(np.argmax(np.sum((V - V[far]) ** 2, axis=1)))
        inits = [np.arange(len(V)) % 2,
                 np.where(np.sum((V - V[far]) ** 2, 1) <= np.sum((V - V[far2]) ** 2, 1), 0, 1)]
        best = None
        for init in inits:
            r = lloyd(V, init)
            if r and (best is None or r[1] < best[1]):
                best = r
        if best is None:
            continue
        e2.append(best[1])
        lab = best[0]
        Tm = np.zeros((2, 2))
        for i in range(1, len(lab)):
            Tm[lab[i - 1], lab[i]] += 1
        h = tot = 0.0
        for row in Tm:
            s = row.sum()
            if not s:
                continue
            for x in row:
                if x:
                    h -= s * (x / s) * np.log2(x / s)
            tot += s
        H.append(h / tot if tot else np.nan)
    out["Shape_Codebook_Cycles"] = int(n)
    if not e1 or n < 8:
        return out
    k1 = 100 * float(np.mean(e1))
    out["Shape_Codebook_K1_Error_percent"] = k1
    gain = ent = np.nan
    if e2:
        k2 = 100 * float(np.mean(e2))
        gain = 100 * (1 - k2 / max(1e-12, k1))
        Hf = [x for x in H if np.isfinite(x)]
        ent = float(np.mean(Hf)) if Hf else np.nan
        out.update({"Shape_Codebook_K2_Error_percent": k2, "Shape_Codebook_K2_Gain_percent": gain,
                    "Shape_Codebook_K2_Transition_Entropy_bits": ent})
    if k1 < CODEBOOK_STABLE_ERROR_PERCENT:
        pattern = "single repeated shape"
    elif np.isfinite(gain) and gain >= 40 and np.isfinite(ent) and ent <= 0.3:
        pattern = "two shapes, predictable order"
    elif np.isfinite(gain) and gain >= 60:
        pattern = "two shapes, unpredictable order"
    else:
        pattern = "variable shape"
    out["Shape_Codebook_Pattern"] = pattern
    return out
