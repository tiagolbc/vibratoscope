"""Raw-contour extremum refinement and complete-cycle measurements.

Author: Tiago Lima Bicalho Cruz

Desktop implementation of the cycle model used by VibratoScope Web 0.9.9
(developed with Peter Pabon). Extrema are detected on the band-passed
detection contour by :func:`core.detect_vibrato_cycles`; this module

1. relocates each extremum on the unfiltered cents contour and refines its
   time and level with a five-point quartic fit (Newton iterations on the
   local polynomial);
2. keeps the detection-contour time for split (double) extrema, whose raw
   location alternates between two nearly equal local extrema;
3. rejects half-cycles that cross an unsupported F0 gap longer than 20 ms or
   whose peak level does not exceed the trough level;
4. decides, from the complete-cycle shape of the raw events, whether the
   contour is asymmetric (median absolute amplitude or duration asymmetry
   above 5 % over at least 8 complete cycles). Only then are the raw times
   used for durations; near-symmetric contours keep the detection times,
   which are less sensitive to frame-level noise;
4b. (desktop addition) uses the detection time for flat raw extrema, whose
   level at the detection time is within 2 % of the local excursion of the
   fitted raw extremum, because their timing is not identifiable on the
   100 Hz analysis grid;
5. measures complete cycles between same-kind extrema (rate, half-extent,
   ascending and descending durations, amplitude and duration asymmetry,
   detrended contour skewness and mean absolute deviation).

Complete-cycle windows advance by one half-cycle and therefore overlap.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

GAP_LIMIT_S = 0.020
SHAPE_ASYMMETRY_THRESHOLD_PERCENT = 5.0
SHAPE_MIN_FULL_CYCLES = 8
RAW_SEARCH_LIMIT_S = 0.055
FLAT_EXTREMUM_FRACTION = 0.02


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


def refine_raw_extrema(times, raw, indices, kinds, detection_times):
    """Relocate detection extrema on the raw contour (web 0.9.9 rule).

    Returns a list of dicts with keys index, time, value, available, split.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    dt = _median_step(times)
    out = []
    m = len(indices)
    for i in range(m):
        t_det = float(detection_times[i])
        left = t_det - float(detection_times[i - 1]) if i > 0 else np.inf
        right = float(detection_times[i + 1]) - t_det if i + 1 < m else np.inf
        spacing = min(left, right)
        radius = max(1, int(np.floor(min(RAW_SEARCH_LIMIT_S, 0.45 * spacing) / dt)))
        idx = local_measurement_extremum_index(raw, int(indices[i]), kinds[i], radius)
        fit = precise_raw_extremum(times, raw, idx, kinds[i])
        if fit is None:
            out.append({"index": idx, "time": t_det, "value": np.nan, "available": False, "split": False})
            continue
        split = is_split_extremum(raw, int(indices[i]), kinds[i], radius, dt, spacing)
        if split:
            out.append({"index": idx, "time": t_det, "value": fit[1], "available": True,
                        "split": True, "raw_time": fit[0]})
        else:
            out.append({"index": idx, "time": fit[0], "value": fit[1], "available": True, "split": False})
    return out


def _apply_flat_extremum_rule(times, raw, events, detection_times, flat_fraction=FLAT_EXTREMUM_FRACTION):
    """Use the detection time when the raw extremum is flat (desktop addition).

    On the 100 Hz desktop grid a shallow double extremum (for example the
    trough of cos(x) + 0.3 cos(2x)) is often not resolved as two local
    extrema, so the split rule of web 0.9.9 does not fire and the raw time
    alternates between the two minima from cycle to cycle. When the raw
    level at the detection time differs from the fitted raw extremum by no
    more than ``flat_fraction`` of the local peak-to-trough excursion, the
    extremum time is not identifiable from the raw contour; the level is
    still read from the raw fit, but the time follows the detection contour.
    Returns the number of extrema affected.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    ok = np.isfinite(times) & np.isfinite(raw)
    if np.sum(ok) < 2:
        return 0
    values = np.array([e["value"] if e["available"] else np.nan for e in events], dtype=float)
    n = 0
    for i, e in enumerate(events):
        if not e["available"] or e.get("split"):
            continue
        neigh = [abs(values[i] - values[j]) for j in (i - 1, i + 1)
                 if 0 <= j < len(values) and np.isfinite(values[j])]
        if not neigh:
            continue
        excursion = float(np.mean(neigh))
        level_at_det = float(np.interp(detection_times[i], times[ok], raw[ok]))
        if abs(e["value"] - level_at_det) <= flat_fraction * excursion:
            e["raw_time"] = e["time"]
            e["time"] = float(detection_times[i])
            e["flat"] = True
            n += 1
    return n


def half_cycle_supported(times, raw, i1, i2, gap_limit_s=GAP_LIMIT_S):
    """False when a run of missing raw values between i1 and i2 exceeds the gap limit."""
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    step = _median_step(times)
    step = 0.0 if not np.isfinite(step) else step
    lo, hi = sorted((int(i1), int(i2)))
    missing_start = -1
    for j in range(lo, hi + 1):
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


def _raw_half_cycles(times, raw, events, kinds):
    hc = []
    for i in range(len(events) - 1):
        e1, e2 = events[i], events[i + 1]
        if kinds[i] == kinds[i + 1] or not (e1["available"] and e2["available"]):
            continue
        if not half_cycle_supported(times, raw, e1["index"], e2["index"]):
            continue
        v1, v2 = e1["value"], e2["value"]
        if (kinds[i] == "peak" and v1 <= v2) or (kinds[i] == "trough" and v2 <= v1):
            continue
        if not (e2["time"] > e1["time"]):
            continue
        hc.append({"t1": e1["time"], "t2": e2["time"], "v1": v1, "v2": v2,
                   "kind1": kinds[i], "kind2": kinds[i + 1], "half_extent_cents": 0.5 * abs(v2 - v1)})
    return hc


def shape_adaptive_extrema(times, raw, indices, kinds, detection_times, detection_values):
    """Choose extremum times and levels following the web 0.9.9 rule.

    Parameters
    ----------
    times, raw : arrays on the analysis grid (raw cents may contain NaN).
    indices, kinds : detection extrema (integer indices, 'peak'/'trough').
    detection_times : refined times of the detection-contour extrema.
    detection_values : raw cents read at the detection times.

    Returns
    -------
    dict with times, values, pair_valid (bool per consecutive pair),
    preserve_shape, median_abs_amplitude_asymmetry_percent,
    median_abs_duration_asymmetry_percent, n_probe_cycles, n_split_extrema.
    """
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    kinds = list(kinds)
    det_t = np.asarray(detection_times, dtype=float)
    det_v = np.asarray(detection_values, dtype=float)
    events = refine_raw_extrema(times, raw, indices, kinds, det_t)
    n_flat = _apply_flat_extremum_rule(times, raw, events, det_t)
    probe = full_cycle_measurements(_raw_half_cycles(times, raw, events, kinds), times, raw)
    amp = np.array([abs(c["amplitude_asymmetry_percent"]) for c in probe], dtype=float)
    dur = np.array([abs(c["duration_asymmetry_percent"]) for c in probe], dtype=float)
    amp_med = float(np.median(amp[np.isfinite(amp)])) if np.any(np.isfinite(amp)) else np.nan
    dur_med = float(np.median(dur[np.isfinite(dur)])) if np.any(np.isfinite(dur)) else np.nan
    preserve = len(probe) >= SHAPE_MIN_FULL_CYCLES and (
        (np.isfinite(amp_med) and amp_med > SHAPE_ASYMMETRY_THRESHOLD_PERCENT)
        or (np.isfinite(dur_med) and dur_med > SHAPE_ASYMMETRY_THRESHOLD_PERCENT))

    m = len(kinds)
    if preserve:
        out_t = np.array([e["time"] for e in events], dtype=float)
        out_v = np.array([e["value"] if e["available"] else np.nan for e in events], dtype=float)
        idx_for_gap = [e["index"] for e in events]
    else:
        out_t = det_t.copy()
        out_v = det_v.copy()
        idx_for_gap = list(indices)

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

    # Keep times strictly increasing for downstream differencing; pairs that
    # violate the order are already marked invalid above.
    for i in range(1, m):
        if not (out_t[i] > out_t[i - 1]):
            out_t[i] = max(det_t[i], np.nextafter(out_t[i - 1], np.inf))

    return {"times": out_t, "values": out_v, "pair_valid": pair_valid,
            "preserve_shape": bool(preserve),
            "median_abs_amplitude_asymmetry_percent": amp_med,
            "median_abs_duration_asymmetry_percent": dur_med,
            "n_probe_cycles": len(probe),
            "n_split_extrema": int(sum(1 for e in events if e.get("split"))),
            "n_flat_extrema": int(n_flat)}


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


def _cv(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2 or np.mean(x) == 0:
        return np.nan
    return float(100.0 * np.std(x, ddof=1) / abs(np.mean(x)))


def _local_perturbation(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2 or np.mean(x) == 0:
        return np.nan
    return float(100.0 * np.mean(np.abs(np.diff(x))) / abs(np.mean(x)))


def _same_anchor_perturbation(full, key):
    """Mean of the local perturbation computed separately for peak- and trough-anchored windows.

    Same-anchor windows are consecutive non-overlapping cycles, so the
    perturbation is not inflated by the alternation of rising and falling
    half-cycle durations in asymmetric but periodic contours.
    """
    vals = []
    for anchor in ("peak", "trough"):
        seq = [c[key] for c in full if c["anchor_kind"] == anchor]
        v = _local_perturbation(seq)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


def summarize_full_cycles(full: Sequence[Dict]) -> Dict[str, float]:
    """Summary of complete-cycle windows (rate, extent, variability and shape)."""
    def arr(key):
        return np.array([c.get(key, np.nan) for c in full], dtype=float)

    def nanmean(key):
        a = arr(key)
        a = a[np.isfinite(a)]
        return float(np.mean(a)) if a.size else np.nan

    rates = arr("rate_hz")
    extents = arr("half_extent_cents")
    return {
        "FullCycle_Windows": int(len(full)),
        "FullCycle_Rate_Hz": nanmean("rate_hz"),
        "FullCycle_Rate_SD_Hz": float(np.nanstd(rates, ddof=1)) if np.sum(np.isfinite(rates)) > 1 else np.nan,
        "FullCycle_Rate_CV_percent": _cv(rates),
        "FullCycle_HalfExtent_cents": nanmean("half_extent_cents"),
        "FullCycle_HalfExtent_SD_cents": float(np.nanstd(extents, ddof=1)) if np.sum(np.isfinite(extents)) > 1 else np.nan,
        "FullCycle_HalfExtent_CV_percent": _cv(extents),
        "FullCycle_Period_Jitter_SameAnchor_percent": _same_anchor_perturbation(full, "period_s"),
        "FullCycle_Extent_Shimmer_SameAnchor_percent": _same_anchor_perturbation(full, "full_extent_cents"),
        "Shape_Upper_Extent_cents": nanmean("upper_extent_cents"),
        "Shape_Lower_Extent_cents": nanmean("lower_extent_cents"),
        "Shape_Amplitude_Asymmetry_percent": nanmean("amplitude_asymmetry_percent"),
        "Shape_Duration_Asymmetry_percent": nanmean("duration_asymmetry_percent"),
        "Shape_Ascending_Duration_s": nanmean("ascending_duration_s"),
        "Shape_Descending_Duration_s": nanmean("descending_duration_s"),
        "Shape_Contour_Skewness": nanmean("contour_skewness"),
        "Shape_Cycle_MAD_cents": nanmean("mean_absolute_deviation_cents"),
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
