"""Cycle-based Core FM regularity index (``CoreFM_Web099``).

Author: Tiago Lima Bicalho Cruz

This module started as a numerical port of the cycle-based Core FM of
VibratoScope Web 0.9.9 (developed with Peter Pabon).  It is reported as a
separate index, ``CoreFM_Web099``, next to the desktop Core FM of
``vibrato_integrated_regularity.py``.  The two indices share the component
weights (0.25, 0.20, 0.10, 0.45), which are a convention and were not derived
from data, and from 2.2.0 the same label thresholds, but not the definitions
of the components, so their values are not interchangeable and their
agreement is not a validation of either.

VibratoScope 2.2.0 changed the following, so values differ from the web
application and from 2.1.x (the keys keep the name ``CoreFM_Web099``):

* every selected region is scored on its own and the regions are combined
  with their durations as weights;
* the vibrato component of a region is band-passed after removing the
  straight line through the region, and the first and last vibrato period
  of the region are not used (filter start-up);
* phase continuity is measured on the band-passed component (2.5-12 Hz)
  with the phase-slip detector of the desktop dynamics layer, and the index
  is a function of the slip fraction alone;
* vibrato must be present: a region whose vibrato component stays below a
  half-extent of 10 cents gives "no vibrato detected";
* local perturbation is taken between consecutive cycles of the same anchor
  (peak to peak, trough to trough), which do not overlap;
* the CVs of rate and half-extent (dynamic stability, nonlinear regularity,
  rolling windows) and the stable core are taken about a slow trend (a
  straight line fitted locally over five periods), so a rate drift or an
  extent ramp is not counted as cycle-to-cycle variability; it still shows
  in the window-to-window change of rolling consistency;
* every component needs all of its terms and the index needs all four
  components: a missing one gives NaN and a note, never a reweighted sum;
* sample entropy without a single match is NaN.

Components (all on 0-100):

* Dynamic stability: 0.40 x inverse(CV rate, 20 %) + 0.35 x inverse(CV
  half-extent, 35 %) + 0.25 x inverse(fragmentation, 100), on the stable
  core of complete cycles.
* Nonlinear regularity: 0.35 x inverse(SampEn excess, 1.0) + 0.20 x
  inverse(CV rate, 25 %) + 0.15 x inverse(CV extent, 50 %) + 0.15 x
  inverse(local rate perturbation, 20 %) + 0.15 x inverse(local extent
  perturbation, 50 %).  Only the first term is nonlinear; the other 65 % are
  cycle statistics.  SampEn (m = 2, r = 0.2 SD) uses an embedding delay of
  one quarter of the vibrato period and is scored as the positive excess
  over the SampEn of a strictly periodic reference (four-harmonic least-
  squares fit with one constant repetition frequency and linear drift),
  processed by the same filter.  A fixed asymmetric shape therefore is not
  penalized.
* Phase continuity: phase advance of the analytic signal of the vibrato
  component over half a period, compared with the advance expected from the
  running median rate over five periods.  A sample is a slip when the excess
  reaches 0.15 cycle and is at least 1.5 times the one-period excess at the
  same instant (a slip is brief; a cycle of different length is not).
  index = 100 x (1 - min(slip fraction / 0.20, 1)), the same function of the
  slip fraction as the phase component of the desktop Core FM.
* Rolling consistency: 100 minus the mean instability of 0.5 s windows
  (step 0.1 s) of complete cycles (local CVs and change of the window mean
  against the window 0.1 s earlier).

inverse(x, cap) = clip(100 x (1 - |x| / cap), 0, 100).  Labels: >= 85 high,
>= 70 moderately high, >= 55 moderate, >= 40 low-to-moderate, otherwise low
regularity (the thresholds of the desktop Core FM).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

DEFINITIONS_VERSION = "2.2.0"
SAMPEN_EXCESS_CAP = 1.0
CORE_WEIGHTS = (0.25, 0.20, 0.10, 0.45)
LABEL_THRESHOLDS = ((85.0, "high regularity"), (70.0, "moderately high regularity"),
                    (55.0, "moderate regularity"), (40.0, "low-to-moderate regularity"))
MIN_CYCLES = 4
# Vibrato is taken as present in a region when the 90th percentile of the
# envelope of its vibrato component reaches this half-extent (the floor of
# the cycle analysis and of the desktop dynamics layer).
MIN_VIBRATO_HALF_EXTENT_CENTS = 10.0
# Band of the component used for phase continuity (wider than the 3-9 Hz
# measurement band, so that a phase slip is not smoothed over a whole cycle).
PHASE_BAND_HZ = (2.5, 12.0)
PHASE_SLIP_FRACTION_CAP = 0.20
# Unvoiced or rejected frames inside a region are bridged by a straight line
# for the phase component when the gap is no longer than this (the limit of
# the desktop dynamics layer); a longer gap splits the region.
MAX_BRIDGED_GAP_S = 0.03
# Cycle-to-cycle variability is measured about a slow trend: a straight line
# fitted locally over this many vibrato periods.
TREND_WINDOW_CYCLES = 5.0
PHASE_SLIP_MIN_CYCLES = 0.15
PHASE_SLIP_WINDOW_CYCLES = 0.5
PHASE_SLIP_LOCALISATION_RATIO = 1.5


# ---------------------------------------------------------------------------
# Elementary statistics (NaN-aware, as in the web code)
# ---------------------------------------------------------------------------

def _finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _mean(x) -> float:
    v = _finite(x)
    return float(np.mean(v)) if v.size else np.nan


def _median(x) -> float:
    v = _finite(x)
    return float(np.median(v)) if v.size else np.nan


def _std(x) -> float:
    v = _finite(x)
    return float(np.std(v, ddof=1)) if v.size >= 2 else np.nan


def cv_percent(x) -> float:
    m, s = _mean(x), _std(x)
    if not np.isfinite(m) or abs(m) < 1e-12 or not np.isfinite(s):
        return np.nan
    return float(abs(s / m) * 100.0)


def inverse_score(value, cap) -> float:
    if not np.isfinite(value):
        return np.nan
    return float(np.clip((1.0 - abs(value) / cap) * 100.0, 0.0, 100.0))


def weighted_mean(values, weights) -> float:
    """Weighted mean over the finite values (weights renormalized)."""
    s = w = 0.0
    for v, k in zip(values, weights):
        if np.isfinite(v) and np.isfinite(k) and k > 0:
            s += v * k
            w += k
    return float(np.clip(s / w, 0.0, 100.0)) if w > 0 else np.nan


def strict_weighted_mean(values, weights) -> float:
    """Weighted mean that needs every value: NaN when one is missing (2.2.0)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return np.nan
    return float(np.clip(np.sum(values * weights) / np.sum(weights), 0.0, 100.0))


def local_perturbation_percent(values) -> float:
    v = _finite(values)
    if v.size < 2:
        return np.nan
    m = np.mean(v)
    return float(100.0 * np.mean(np.abs(np.diff(v))) / abs(m)) if m != 0 else np.nan


def same_anchor_perturbation_percent(cycles: Sequence[Dict], key: str) -> float:
    """Local perturbation between consecutive cycles of the same anchor (2.2.0).

    Complete-cycle windows are listed one per half-cycle, so neighbours in
    the list share a half-cycle and their difference is about half of the
    difference between whole consecutive cycles.  Peak-anchored and
    trough-anchored windows are each a series of non-overlapping cycles; the
    result is the mean of the two series.
    """
    anchors = [c.get("anchor_kind") for c in cycles]
    if any(a is None for a in anchors):
        groups = [list(cycles[0::2]), list(cycles[1::2])]
    else:
        groups = [[c for c in cycles if c.get("anchor_kind") == a] for a in dict.fromkeys(anchors)]
    vals = [local_perturbation_percent([c[key] for c in g]) for g in groups]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def label_core_fm(score, vibrato_detected: bool = True) -> str:
    if not vibrato_detected:
        return "no vibrato detected"
    if not np.isfinite(score):
        return "not available"
    for threshold, label in LABEL_THRESHOLDS:
        if score >= threshold:
            return label
    return "low regularity"


# ---------------------------------------------------------------------------
# Contour filtering (second-order sections, zero initial state, as in web)
# ---------------------------------------------------------------------------

def _interpolate_nans(x) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    ok = np.isfinite(x)
    if not ok.any():
        return x
    idx = np.arange(x.size)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _biquad(kind: str, fs: float, fc: float, q: float = np.sqrt(0.5)):
    w = 2.0 * np.pi * fc / fs
    alpha = np.sin(w) / (2.0 * q)
    c = np.cos(w)
    if kind == "highpass":
        b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2])
    else:
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
    a = np.array([1 + alpha, -2 * c, 1 - alpha])
    return b / a[0], a / a[0]


def _filtfilt_zero_state(x, b, a):
    y = lfilter(b, a, x)
    return lfilter(b, a, y[::-1])[::-1]


def bandpass_vibrato_contour(cents, fs, low=3.0, high=9.0) -> np.ndarray:
    cents = np.asarray(cents, dtype=float)
    nan_mask = ~np.isfinite(cents)
    if np.sum(~nan_mask) < 5:
        return np.full(cents.size, np.nan)
    y = _interpolate_nans(cents)
    y = _filtfilt_zero_state(y, *_biquad("highpass", fs, low))
    y = _filtfilt_zero_state(y, *_biquad("lowpass", fs, high))
    y[nan_mask] = np.nan
    return y


def moving_average_nan(x, window=3) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    half = window // 2
    out = np.full(x.size, np.nan)
    for i in range(x.size):
        seg = x[max(0, i - half):min(x.size, i + half + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = seg.mean()
    return out


def _remove_line(x) -> np.ndarray:
    """x minus its least-squares straight line (finite samples)."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x.copy()
    idx = np.arange(x.size, dtype=float)
    slope, intercept = np.polyfit(idx[ok], x[ok], 1)
    return x - (slope * idx + intercept)


def region_vibrato_component(cents, fs, low=3.0, high=9.0) -> np.ndarray:
    """Vibrato component of one region (2.2.0).

    The straight line through the region is removed before the band-pass,
    so the level of the region against the rest of the file (another note, a
    file median) and its slope do not start the filters with a step.  The
    first vibrato period after the start and before the end still carries
    the filter start-up and is left out by the caller.
    """
    return moving_average_nan(bandpass_vibrato_contour(_remove_line(cents), fs, low, high), 3)


def _bridge_short_gaps(x, max_gap_samples: int) -> np.ndarray:
    """Linear interpolation over interior NaN runs of at most max_gap_samples."""
    x = np.asarray(x, dtype=float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    filled = _interpolate_nans(x)
    for a, b in _true_runs(~ok):
        if a > 0 and b < x.size - 1 and (b - a + 1) <= max_gap_samples:
            x[a:b + 1] = filled[a:b + 1]
    return x


def _trim_edges(x, n_trim: int) -> np.ndarray:
    """NaN in the first and last n_trim samples of the finite span of x."""
    x = np.asarray(x, dtype=float).copy()
    ok = np.flatnonzero(np.isfinite(x))
    if ok.size == 0 or n_trim <= 0:
        return x
    x[:ok[0] + n_trim] = np.nan
    x[max(0, ok[-1] - n_trim + 1):] = np.nan
    return x


# ---------------------------------------------------------------------------
# Stable core and fragmentation
# ---------------------------------------------------------------------------

def _true_runs(mask) -> List[Tuple[int, int]]:
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            runs.append((start, i if m else i - 1))
            start = None
    return runs


def cycle_groups(cycles: Sequence[Dict]) -> np.ndarray:
    """Number of the uninterrupted stretch each cycle belongs to (2.2.0).

    Complete-cycle windows follow each other every half period.  Where the
    centres of two neighbours are more than 1.5 periods apart the vibrato
    was interrupted (straight tone, unvoiced gap, rejected cycles) and a new
    stretch starts.
    """
    t = np.array([c.get("center_time_s", np.nan) for c in cycles], dtype=float)
    groups = np.zeros(t.size, dtype=int)
    rate = _median([c["rate_hz"] for c in cycles])
    if t.size < 2 or not (np.isfinite(rate) and rate > 0):
        return groups
    with np.errstate(invalid="ignore"):
        breaks = np.diff(t) > 1.5 / rate
    groups[1:] = np.cumsum(breaks.astype(int))
    return groups


def cycle_trend(cycles: Sequence[Dict], key: str, window_cycles: float = TREND_WINDOW_CYCLES) -> np.ndarray:
    """Slow trend of a cycle series (2.2.0).

    For each cycle, the value at its centre of the straight line fitted to
    the cycles whose centres lie within half of ``window_cycles`` periods
    (periods of the median rate).  With fewer than three such cycles the
    trend is their mean.  A linear drift or ramp is reproduced exactly.  The
    fit never crosses an interruption of the vibrato (cycle_groups).
    """
    t = np.array([c.get("center_time_s", np.nan) for c in cycles], dtype=float)
    v = np.array([c[key] for c in cycles], dtype=float)
    trend = np.full(v.size, np.nan)
    ok = np.isfinite(t) & np.isfinite(v)
    rate = _median([c["rate_hz"] for c in cycles])
    if ok.sum() == 0 or not (np.isfinite(rate) and rate > 0):
        return trend
    half = 0.5 * float(window_cycles) / rate
    groups = cycle_groups(cycles)
    for i in np.flatnonzero(ok):
        near = ok & (groups == groups[i]) & (np.abs(t - t[i]) <= half + 1e-9)
        if near.sum() >= 3 and np.ptp(t[near]) > 0:
            slope, intercept = np.polyfit(t[near] - t[i], v[near], 1)
            trend[i] = intercept
        else:
            trend[i] = float(np.mean(v[near]))
    return trend


def detrended_cv_percent(values, trend) -> float:
    """SD of values about their trend, in percent of the mean value."""
    values = np.asarray(values, dtype=float)
    trend = np.asarray(trend, dtype=float)
    ok = np.isfinite(values) & np.isfinite(trend)
    if ok.sum() < 2:
        return np.nan
    m = float(np.mean(values[ok]))
    if abs(m) < 1e-12:
        return np.nan
    return float(100.0 * np.std((values - trend)[ok], ddof=1) / abs(m))


def stable_cycle_subset(cycles: Sequence[Dict]) -> Dict:
    """Stable core of the cycles and fragmentation.

    2.2.0: a cycle is stable when its rate and half-extent stay within the
    tolerances of the local slow trend (cycle_trend), not of the median of
    the whole region, so a drift or ramp does not put its ends outside the
    core.  A stable run ends where the vibrato is interrupted
    (cycle_groups), so an interrupted vibrato has several runs and a
    fragmentation above zero.
    """
    rate = np.array([c["rate_hz"] for c in cycles], dtype=float)
    ext = np.array([c["half_extent_cents"] for c in cycles], dtype=float)
    valid = np.isfinite(rate) & np.isfinite(ext)
    if valid.sum() < 4:
        return {"stable_idx": list(np.flatnonzero(valid)), "fragmentation": np.nan}
    core_r, core_e = np.median(rate[valid]), np.median(ext[valid])
    trend_r, trend_e = cycle_trend(cycles, "rate_hz"), cycle_trend(cycles, "half_extent_cents")
    trend_r = np.where(np.isfinite(trend_r), trend_r, core_r)
    trend_e = np.where(np.isfinite(trend_e), trend_e, core_e)
    tol_r = np.maximum(0.20, 0.15 * np.abs(trend_r))
    tol_e = np.maximum(3.0, 0.25 * np.abs(trend_e))
    with np.errstate(invalid="ignore"):
        cand = list(valid & (np.abs(rate - trend_r) <= tol_r) & (np.abs(ext - trend_e) <= tol_e))
    for i in range(1, len(cand) - 1):
        if not cand[i] and cand[i - 1] and cand[i + 1]:
            cand[i] = True
    groups = cycle_groups(cycles)

    def runs_of(mask):
        """Runs of True that do not cross an interruption."""
        out = []
        for a, b in _true_runs(mask):
            start = a
            for i in range(a + 1, b + 1):
                if groups[i] != groups[i - 1]:
                    out.append((start, i - 1))
                    start = i
            out.append((start, b))
        return out

    for a, b in runs_of(cand):
        if b - a + 1 < 3:
            for i in range(a, b + 1):
                cand[i] = False
    runs = runs_of(cand)
    chosen, best = None, -np.inf
    for a, b in runs:
        score = (b - a + 1) * 2.0 + inverse_score(cv_percent(rate[a:b + 1]), 20) * 0.25 \
            + inverse_score(cv_percent(ext[a:b + 1]), 35) * 0.25
        if np.isfinite(score) and score > best:
            best, chosen = score, (a, b)
    mask = [False] * len(cycles)
    if chosen:
        for i in range(chosen[0], chosen[1] + 1):
            mask[i] = True
    else:
        mask = list(cand)
    if sum(mask) < 4:
        mask = list(valid)
    sel_runs = runs_of(mask)
    sel = sel_runs[0] if sel_runs else None
    unstable = 1.0 - sum(mask) / len(mask)
    has_before = bool(sel and sel[0] > 0)
    has_after = bool(sel and sel[1] < len(cycles) - 1)
    n_phases = 3 + int(has_before) + int(has_after) + min(1, max(0, len(runs) - 1))
    frag = float(np.clip(25 * max(0, len(sel_runs) - 1) + 10 * max(0, n_phases - 3) + 50 * unstable, 0, 100))
    return {"stable_idx": [i for i, m in enumerate(mask) if m], "fragmentation": frag,
            "core_rate_hz": float(core_r), "core_half_extent_cents": float(core_e)}


# ---------------------------------------------------------------------------
# Sample entropy with embedding delay and periodic reference
# ---------------------------------------------------------------------------

def sample_entropy_delay(x, m=2, rf=0.2, tau=1) -> float:
    """SampEn(m, r = rf x SD) with embedding delay tau, Chebyshev distance.

    2.2.0: NaN when no template of length m + 1 matches (the entropy is not
    defined then; the value log(B) returned before was 0 for B = 1).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    span = m * tau
    starts = [i for i in range(n - span) if all(np.isfinite(x[i + k * tau]) for k in range(m + 1))]
    if len(starts) < 2:
        return np.nan
    sd = _std(x)
    if not np.isfinite(sd):
        return np.nan
    if sd == 0:
        return 0.0
    tol = rf * sd
    s = np.asarray(starts)
    emb = np.stack([x[s + k * tau] for k in range(m)], axis=1)
    nxt = x[s + m * tau]
    A = B = 0
    for a in range(len(s) - 1):
        d = np.max(np.abs(emb[a + 1:] - emb[a]), axis=1)
        match = d <= tol
        B += int(np.sum(match))
        A += int(np.sum(match & (np.abs(nxt[a + 1:] - nxt[a]) <= tol)))
    if A > 0 and B > 0:
        return float(-np.log(A / B))
    return np.nan


def calibrated_entropy(component, fs, cycles, times, raw, trim_samples: int = 0) -> Dict:
    """SampEn of the component and of its periodic reference.

    component : vibrato component of the region (NaN where not used).
    raw : contour of the region in cents; the reference is fitted to it and
        passed through region_vibrato_component, then cut like the component.
    2.2.0: ``excess`` is NaN when the reference is not available (it was the
    observed SampEn, a different quantity).
    """
    rate = _median([c["rate_hz"] for c in cycles])
    tau = max(1, int(round(fs / (4 * rate)))) if np.isfinite(rate) and rate > 0 and fs > 0 else 1
    component = np.asarray(component, dtype=float)
    observed = sample_entropy_delay(component, 2, 0.2, tau)
    out = {"observed": observed, "reference": np.nan, "excess": np.nan, "delay_samples": tau,
           "available": False}
    if not np.isfinite(observed) or not (rate > 0):
        return out
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    origin, span = times[0], times[-1] - times[0]
    kind = cycles[0].get("anchor_kind") if cycles else None
    events = [c["start_time_s"] for c in cycles if c.get("anchor_kind") == kind and np.isfinite(c["start_time_s"])]
    freq = rate
    if len(events) >= 4:
        ph = [0.0]
        for i in range(1, len(events)):
            ph.append(ph[-1] + max(1, round((events[i] - events[i - 1]) * rate)))
        ev, ph = np.asarray(events), np.asarray(ph)
        den = np.sum((ev - ev.mean()) ** 2)
        if den > 0:
            slope = np.sum((ev - ev.mean()) * (ph - ph.mean())) / den
            if 0.8 * rate < slope < 1.2 * rate:
                freq = float(slope)
    H = 4

    def features(t):
        th = 2 * np.pi * freq * (t - origin)
        cols = [np.ones_like(t), (t - origin) / max(span, 1e-9) - 0.5]
        for k in range(1, H + 1):
            cols += [np.cos(k * th), np.sin(k * th)]
        return np.stack(cols, axis=1)

    use = np.isfinite(component) & np.isfinite(raw)
    if use.sum() < 4 * (2 + 2 * H):
        return out
    X = features(times[use])
    try:
        coef, *_ = np.linalg.lstsq(X, raw[use], rcond=None)
    except np.linalg.LinAlgError:
        return out
    ref_raw = np.full(times.size, np.nan)
    ok = np.isfinite(raw)
    ref_raw[ok] = features(times[ok]) @ coef
    ref = region_vibrato_component(ref_raw, fs, 3.0, 9.0)
    ref[~np.isfinite(component)] = np.nan
    reference = sample_entropy_delay(ref, 2, 0.2, tau)
    if np.isfinite(reference):
        out.update({"reference": reference, "frequency_hz": freq, "available": True,
                    "excess": max(0.0, observed - reference)})
    return out


# ---------------------------------------------------------------------------
# Phase continuity
# ---------------------------------------------------------------------------

def _analytic_signal(values, fs):
    n = values.size
    pad = min(n - 1, int(np.ceil(0.5 * fs)))
    size = 1
    while size < n + 2 * pad:
        size *= 2
    period = 2 * (n - 1)
    k = np.arange(size)
    j = np.mod(k - pad, period)
    j = np.where(j >= n, period - j, j)
    spec = np.fft.fft(values[j])
    gain = np.zeros(size)
    gain[0] = 1
    gain[1:size // 2] = 2
    gain[size // 2] = 1
    z = np.fft.ifft(spec * gain)
    return z[pad:pad + n]


def _rolling_median(x, window):
    x = np.asarray(x, dtype=float)
    half = window // 2
    return np.array([_median(x[max(0, i - half):min(x.size, i + half + 1)]) for i in range(x.size)])


def _odd(n: int) -> int:
    n = int(max(1, n))
    return n if n % 2 == 1 else n + 1


def _centred_mean(x, window: int) -> np.ndarray:
    """Centred moving average; the window shrinks symmetrically at the ends."""
    x = np.asarray(x, dtype=float)
    half = window // 2
    c = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(x.size)
    h = np.minimum(np.minimum(idx, x.size - 1 - idx), half)
    return (c[idx + h + 1] - c[idx - h]) / (2 * h + 1)


def phase_continuity(component, fs, cycles) -> Dict:
    """Phase-slip continuity of the vibrato component (2.2.0).

    The analytic signal is taken from the band-passed vibrato component, so
    pitch movement below the vibrato band and tracker noise above it do not
    enter (2.1.x used the raw contour after removing a straight line).  The
    detector is that of the desktop dynamics layer: the mean instantaneous
    rate over half a period against the running median, over five periods,
    of the one-period mean rate.  A sample is a slip when the phase excess
    over the short window reaches PHASE_SLIP_MIN_CYCLES and the short-window
    deviation is at least PHASE_SLIP_LOCALISATION_RATIO times the one-period
    deviation.  The index is 100 x (1 - min(slip fraction / 0.20, 1)); it does
    not use the typical size of the deviation, which is not zero for a
    periodic non-sinusoidal waveform.  Returns index, slip_fraction,
    slip_count (events), evaluated_samples, segments.
    """
    component = np.asarray(component, dtype=float)
    nominal = _median([c["rate_hz"] for c in cycles])
    out = {"index": np.nan, "slip_fraction": np.nan, "slip_count": 0, "evaluated_samples": 0, "segments": 0}
    if not (np.isfinite(nominal) and nominal > 0 and fs > 0):
        return out
    period = max(3, int(round(fs / nominal)))
    short_window = _odd(max(3, int(round(PHASE_SLIP_WINDOW_CYCLES * period))))
    effective_cycles = short_window / float(period)
    threshold = PHASE_SLIP_MIN_CYCLES / effective_cycles      # relative rate deviation
    evaluated = slips = events = segments = 0
    for start, end in _true_runs(np.isfinite(component)):
        v = component[start:end + 1]
        if v.size < max(8, 3 * period):
            continue
        z = _analytic_signal(v - v.mean(), fs)
        phase = np.unwrap(np.angle(z))
        env = np.abs(z)
        inst = np.gradient(phase) * fs / (2.0 * np.pi)
        short = _centred_mean(inst, short_window)
        per = _centred_mean(inst, _odd(period))
        ref = _rolling_median(per, _odd(5 * period))
        dev = np.abs(short - ref)
        dev[dev < PHASE_SLIP_LOCALISATION_RATIO * np.abs(per - ref)] = 0.0
        rel = dev / np.maximum(np.abs(ref), 1e-6)
        use = np.zeros(v.size, dtype=bool)
        edge = period                      # analytic-signal ends of the segment
        use[edge:v.size - edge] = True
        use &= env >= max(1.0, 0.2 * np.median(env))
        if not use.any():
            continue
        slip = use & (rel > threshold)
        evaluated += int(use.sum())
        slips += int(slip.sum())
        events += len(_true_runs(slip))
        segments += 1
    out.update({"evaluated_samples": evaluated, "segments": segments, "slip_count": events})
    if evaluated < 8:
        return out
    frac = slips / evaluated
    out.update({"index": float(np.clip(100.0 * (1.0 - frac / PHASE_SLIP_FRACTION_CAP), 0.0, 100.0)),
                "slip_fraction": float(frac)})
    return out


# ---------------------------------------------------------------------------
# Rolling consistency
# ---------------------------------------------------------------------------

def rolling_consistency(cycles) -> float:
    """100 - mean instability of 0.5 s windows of complete cycles.

    2.2.0: the change of the window mean is taken against the window 0.10 s
    earlier, computed for every window; a window is used only when it and
    the earlier one hold at least three cycles, so all four terms are always
    present (the first window used to be scored on its CVs alone).  The CV
    of a window is the SD about the slow trend (cycle_trend) divided by the
    window mean; a drift or ramp shows in the change of the window mean.
    """
    if len(cycles) < 5:
        return np.nan
    centers = np.array([c["center_time_s"] for c in cycles], dtype=float)
    rates = np.array([c["rate_hz"] for c in cycles], dtype=float)
    exts = np.array([c["half_extent_cents"] for c in cycles], dtype=float)
    rate_res = rates - cycle_trend(cycles, "rate_hz")
    ext_res = exts - cycle_trend(cycles, "half_extent_cents")
    vc = _finite(centers)
    if vc.size < 5:
        return np.nan
    t0, t1 = vc.min(), vc.max()
    if not t1 > t0:
        return np.nan
    W, S, LAG = 0.50, 0.10, 0.10
    wins = []
    c = t0 + 0.5 * W
    while c <= t1 - 0.5 * W + 1e-9:
        wins.append(c)
        c += S
    if not wins:
        return np.nan

    def stats(center):
        ind = np.flatnonzero((centers >= center - 0.5 * W) & (centers <= center + 0.5 * W))
        ok = ind[np.isfinite(rates[ind]) & np.isfinite(exts[ind])
                 & np.isfinite(rate_res[ind]) & np.isfinite(ext_res[ind])]
        if ok.size < 3:
            return None
        mr, me = _mean(rates[ok]), _mean(exts[ok])
        if abs(mr) < 1e-12 or abs(me) < 1e-12:
            return None
        return (mr, 100.0 * float(np.std(rate_res[ok], ddof=1)) / abs(mr),
                me, 100.0 * float(np.std(ext_res[ok], ddof=1)) / abs(me))

    inst = []
    for c in wins:
        now, before = stats(c), stats(c - LAG)
        if now is None or before is None or abs(now[0]) < 1e-12 or abs(now[2]) < 1e-12:
            continue
        rd = abs(now[0] - before[0]) / abs(now[0])
        ed = abs(now[2] - before[2]) / abs(now[2])
        terms = [np.clip(now[1] / 20, 0, 1) * 100, np.clip(now[3] / 35, 0, 1) * 100,
                 np.clip(rd / 0.30, 0, 1) * 100, np.clip(ed / 0.40, 0, 1) * 100]
        s = strict_weighted_mean(terms, [0.35, 0.35, 0.15, 0.15])
        if np.isfinite(s):
            inst.append(s)
    return float(100 - np.mean(inst)) if inst else np.nan


# ---------------------------------------------------------------------------
# One region
# ---------------------------------------------------------------------------

def _component_half_extent(component, fs) -> float:
    """90th percentile of the envelope of the vibrato component (cents)."""
    component = np.asarray(component, dtype=float)
    ok = np.isfinite(component)
    if ok.sum() < 8:
        return np.nan
    env = np.abs(_analytic_signal(_interpolate_nans(component), fs))
    return float(np.percentile(env[ok], 90))


def score_region(cycles: Sequence[Dict], times, cents, fs: float, a: float, b: float) -> Dict[str, object]:
    """Components and index of one region [a, b] (times in seconds)."""
    out = {"core": np.nan, "dyn": np.nan, "nonlin": np.nan, "phase": np.nan, "roll": np.nan,
           "sampen_observed": np.nan, "sampen_reference": np.nan, "sampen_excess": np.nan,
           "fragmentation": np.nan, "phase_slip_count": 0, "cycles": len(cycles),
           "component_half_extent": np.nan, "vibrato_detected": False, "note": ""}
    scope = (times >= a) & (times <= b)
    finite_scope = scope & np.isfinite(cents)
    if finite_scope.sum() < 5:
        out["note"] = "no voiced frames"
        return out
    tt = times[scope]
    raw = cents[scope]
    full_component = region_vibrato_component(raw, fs, 3.0, 9.0)
    half_extent = _component_half_extent(full_component, fs)
    out["component_half_extent"] = half_extent
    if not (len(cycles) >= 1 and np.isfinite(half_extent) and half_extent >= MIN_VIBRATO_HALF_EXTENT_CENTS):
        out["note"] = (f"no vibrato detected: vibrato component of {half_extent:.1f} cents half-extent, "
                       f"{len(cycles)} complete cycles")
        return out
    out["vibrato_detected"] = True
    if len(cycles) < MIN_CYCLES:
        out["note"] = f"not available: {len(cycles)} complete cycles, {MIN_CYCLES} are needed"
        return out

    rate = _median([c["rate_hz"] for c in cycles])
    period = max(1, int(round(fs / rate)))
    component = _trim_edges(full_component, period)
    # 2.2.0: short gaps (frames removed by the outlier filter, brief
    # devoicing) are bridged; otherwise a gap in every cycle leaves no
    # segment long enough for the analytic signal.
    max_gap = max(int(round(MAX_BRIDGED_GAP_S * fs)), 3)
    phase_component = _trim_edges(
        region_vibrato_component(_bridge_short_gaps(raw, max_gap), fs, *PHASE_BAND_HZ), period)

    st = stable_cycle_subset(cycles)
    stable = [cycles[i] for i in st["stable_idx"]] if len(st["stable_idx"]) >= 4 else list(cycles)
    # CVs about the slow trend of the stable cycles (2.2.0).
    cvr = detrended_cv_percent([c["rate_hz"] for c in stable], cycle_trend(stable, "rate_hz"))
    cve = detrended_cv_percent([c["half_extent_cents"] for c in stable],
                               cycle_trend(stable, "half_extent_cents"))
    frag = st["fragmentation"]
    dyn = strict_weighted_mean([inverse_score(cvr, 20), inverse_score(cve, 35), inverse_score(frag, 100)],
                               [0.40, 0.35, 0.25])
    ent = calibrated_entropy(component, fs, cycles, tt, raw)
    nonlin = strict_weighted_mean(
        [inverse_score(ent["excess"], SAMPEN_EXCESS_CAP), inverse_score(cvr, 25), inverse_score(cve, 50),
         inverse_score(same_anchor_perturbation_percent(stable, "rate_hz"), 20),
         inverse_score(same_anchor_perturbation_percent(stable, "half_extent_cents"), 50)],
        [0.35, 0.20, 0.15, 0.15, 0.15])
    ph = phase_continuity(phase_component, fs, cycles)
    roll = rolling_consistency(cycles)
    core = strict_weighted_mean([dyn, nonlin, ph["index"], roll], CORE_WEIGHTS)
    missing = [name for name, v in (("dynamic stability", dyn), ("nonlinear regularity", nonlin),
                                    ("phase continuity", ph["index"]), ("rolling consistency", roll))
               if not np.isfinite(v)]
    out.update({"core": core, "dyn": dyn, "nonlin": nonlin, "phase": ph["index"], "roll": roll,
                "sampen_observed": ent["observed"], "sampen_reference": ent["reference"],
                "sampen_excess": ent["excess"], "fragmentation": frag,
                "phase_slip_count": int(ph["slip_count"]),
                "note": ("not available, missing: " + ", ".join(missing)) if missing else ""})
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def compute_web_corefm(full_cycles: Sequence[Dict], times, f0_hz,
                       regions: Optional[Sequence[Tuple[float, float]]] = None) -> Dict[str, object]:
    """Cycle-based Core FM from complete-cycle windows and the native F0 track.

    full_cycles : output of cycle_model.full_cycle_measurements.
    times, f0_hz : native tracker frames (unvoiced as NaN or <= 0).
    regions : analysed regions (default: the whole track).  From 2.2.0 each
        region is scored on its own, from the cycles whose centre lies in it
        and the frames inside it; the regions that have an index are
        combined with their durations as weights.

    The index is NaN, with the reason in CoreFM_Web099_Note, when no region
    can be scored: label "no vibrato detected" when the vibrato component of
    every region stays below 10 cents of half-extent (or has no complete
    cycle), "not available" when a region has fewer than four cycles or a
    component cannot be computed.
    """
    out = {"CoreFM_Web099": np.nan, "CoreFM_Web099_Label": "not available",
           "CoreFM_Web099_DynamicStability": np.nan, "CoreFM_Web099_NonlinearRegularity": np.nan,
           "CoreFM_Web099_PhaseContinuity": np.nan, "CoreFM_Web099_RollingConsistency": np.nan,
           "CoreFM_Web099_SampEn_Observed": np.nan, "CoreFM_Web099_SampEn_Reference": np.nan,
           "CoreFM_Web099_SampEn_Excess": np.nan, "CoreFM_Web099_Fragmentation": np.nan,
           "CoreFM_Web099_Cycles": 0, "CoreFM_Web099_PhaseSlipCount": 0,
           "CoreFM_Web099_RegionsTotal": 0, "CoreFM_Web099_RegionsScored": 0,
           "CoreFM_Web099_Note": "", "CoreFM_Web099_DefinitionsVersion": DEFINITIONS_VERSION}
    cycles = [c for c in full_cycles
              if 2.0 <= c.get("rate_hz", np.nan) <= 15.0 and c.get("shape_support_fraction", 0) >= 0.90]
    cycles.sort(key=lambda c: c["start_time_s"])
    times = np.asarray(times, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    f0 = np.where(np.isfinite(f0) & (f0 > 0), f0, np.nan)
    d = np.diff(times)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0 or not np.any(np.isfinite(f0)):
        out["CoreFM_Web099_Note"] = "no voiced frames"
        return out
    fs = 1.0 / float(np.median(d))
    cents = 1200.0 * np.log2(f0 / np.nanmedian(f0))
    regions = [(float(a), float(b)) for a, b in (regions or [(times[0], times[-1])])]
    out["CoreFM_Web099_RegionsTotal"] = len(regions)

    parts = []
    for a, b in regions:
        in_region = [c for c in cycles if a <= c.get("center_time_s", 0.5 * (c["start_time_s"] + c["end_time_s"])) <= b]
        part = score_region(in_region, times, cents, fs, a, b)
        part["duration"] = max(0.0, min(b, float(times[-1])) - max(a, float(times[0])))
        parts.append(part)
    out["CoreFM_Web099_Cycles"] = int(sum(p["cycles"] for p in parts))

    scored = [p for p in parts if np.isfinite(p["core"]) and p["duration"] > 0]
    detected = any(p["vibrato_detected"] for p in parts)
    notes = [f"region {i}: {p['note']}" for i, p in enumerate(parts, start=1) if p["note"]]
    if len(parts) > 1:
        notes.insert(0, f"{len(scored)} of {len(parts)} regions scored and combined by duration")
    out["CoreFM_Web099_Note"] = "; ".join(notes)
    if not scored:
        out["CoreFM_Web099_Label"] = label_core_fm(np.nan, detected)
        return out

    w = np.array([p["duration"] for p in scored], dtype=float)

    def combine(key):
        v = np.array([p[key] for p in scored], dtype=float)
        ok = np.isfinite(v)
        return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan

    dyn, nonlin, phase, roll = combine("dyn"), combine("nonlin"), combine("phase"), combine("roll")
    core = strict_weighted_mean([dyn, nonlin, phase, roll], CORE_WEIGHTS)
    out.update({"CoreFM_Web099": core, "CoreFM_Web099_Label": label_core_fm(core),
                "CoreFM_Web099_DynamicStability": dyn, "CoreFM_Web099_NonlinearRegularity": nonlin,
                "CoreFM_Web099_PhaseContinuity": phase, "CoreFM_Web099_RollingConsistency": roll,
                "CoreFM_Web099_SampEn_Observed": combine("sampen_observed"),
                "CoreFM_Web099_SampEn_Reference": combine("sampen_reference"),
                "CoreFM_Web099_SampEn_Excess": combine("sampen_excess"),
                "CoreFM_Web099_Fragmentation": combine("fragmentation"),
                "CoreFM_Web099_PhaseSlipCount": int(sum(p["phase_slip_count"] for p in scored)),
                "CoreFM_Web099_RegionsScored": len(scored)})
    return out
