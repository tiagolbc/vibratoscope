"""Core FM regularity index as calibrated in VibratoScope Web 0.9.9.

Author: Tiago Lima Bicalho Cruz

This module is a numerical port of the cycle-based Core FM of VibratoScope
Web 0.9.9 (developed with Peter Pabon). It is reported as a separate index,
``CoreFM_Web099``. The published desktop Core FM (VibratoScope 2.0.3,
``vibrato_integrated_regularity.py``) is unchanged and remains the default.
The two indices share the component weights (0.25, 0.20, 0.10, 0.45) but
not the definitions of the components, so their values are not
interchangeable and their agreement is not a validation of either.

Components (all on 0-100):

* Dynamic stability: 0.40 x inverse(CV rate, 20 %) + 0.35 x inverse(CV
  half-extent, 35 %) + 0.25 x inverse(fragmentation, 100), on the stable
  core of complete cycles.
* Nonlinear regularity: 0.35 x inverse(SampEn excess, 1.0) + 0.20 x
  inverse(CV rate, 25 %) + 0.15 x inverse(CV extent, 50 %) + 0.15 x
  inverse(local rate perturbation, 20 %) + 0.15 x inverse(local extent
  perturbation, 50 %). SampEn (m = 2, r = 0.2 SD) uses an embedding delay
  of one quarter of the vibrato period and is scored as the positive excess
  over the SampEn of a strictly periodic reference (four-harmonic least-
  squares fit with one constant repetition frequency and linear drift),
  processed by the same filter. A fixed asymmetric shape therefore is not
  penalized.
* Phase continuity: fraction of samples whose analytic-phase increment over
  one vibrato period departs from the increment expected from the cycle
  rate by more than pi/4; index = 100 x (1 - fraction / 0.20).
* Rolling consistency: 100 minus the mean instability of 0.5 s windows
  (step 0.1 s) of complete cycles (local CVs and window-to-window drift).

inverse(x, cap) = clip(100 x (1 - |x| / cap), 0, 100). Labels: >= 80 high,
>= 65 moderate-to-high, >= 50 moderate/variable, otherwise low or unstable.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

SAMPEN_EXCESS_CAP = 1.0
CORE_WEIGHTS = (0.25, 0.20, 0.10, 0.45)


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
    s = w = 0.0
    for v, k in zip(values, weights):
        if np.isfinite(v) and np.isfinite(k) and k > 0:
            s += v * k
            w += k
    return float(np.clip(s / w, 0.0, 100.0)) if w > 0 else np.nan


def local_perturbation_percent(values) -> float:
    v = _finite(values)
    if v.size < 2:
        return np.nan
    m = np.mean(v)
    return float(100.0 * np.mean(np.abs(np.diff(v))) / abs(m)) if m != 0 else np.nan


def label_core_fm(score) -> str:
    if not np.isfinite(score):
        return "not available"
    if score >= 80:
        return "high regularity"
    if score >= 65:
        return "moderate-to-high regularity"
    if score >= 50:
        return "moderate/variable"
    return "low or unstable regularity"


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


def stable_cycle_subset(cycles: Sequence[Dict]) -> Dict:
    rate = np.array([c["rate_hz"] for c in cycles], dtype=float)
    ext = np.array([c["half_extent_cents"] for c in cycles], dtype=float)
    valid = np.isfinite(rate) & np.isfinite(ext)
    if valid.sum() < 4:
        return {"stable_idx": list(np.flatnonzero(valid)), "fragmentation": np.nan}
    core_r, core_e = np.median(rate[valid]), np.median(ext[valid])
    tol_r, tol_e = max(0.20, 0.15 * core_r), max(3.0, 0.25 * core_e)
    cand = list(valid & (np.abs(rate - core_r) <= tol_r) & (np.abs(ext - core_e) <= tol_e))
    for i in range(1, len(cand) - 1):
        if not cand[i] and cand[i - 1] and cand[i + 1]:
            cand[i] = True
    for a, b in _true_runs(cand):
        if b - a + 1 < 3:
            for i in range(a, b + 1):
                cand[i] = False
    runs = _true_runs(cand)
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
    sel_runs = _true_runs(mask)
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
    return float(np.log(B)) if B > 0 else np.nan


def calibrated_entropy(component, fs, cycles, times, raw) -> Dict:
    rate = _median([c["rate_hz"] for c in cycles])
    tau = max(1, int(round(fs / (4 * rate)))) if np.isfinite(rate) and rate > 0 and fs > 0 else 1
    observed = sample_entropy_delay(component, 2, 0.2, tau)
    out = {"observed": observed, "reference": np.nan, "excess": observed, "delay_samples": tau,
           "available": False}
    if not np.isfinite(observed) or not (rate > 0):
        return out
    times = np.asarray(times, dtype=float)
    raw = np.asarray(raw, dtype=float)
    component = np.asarray(component, dtype=float)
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
    ref = moving_average_nan(bandpass_vibrato_contour(ref_raw, fs, 3.0, 9.0), 3)
    ref[~np.isfinite(component)] = np.nan
    reference = sample_entropy_delay(ref, 2, 0.2, tau)
    out.update({"reference": reference, "frequency_hz": freq, "available": bool(np.isfinite(reference)),
                "excess": max(0.0, observed - reference) if np.isfinite(reference) else observed})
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


def phase_continuity(raw, fs, cycles, times) -> Dict:
    raw = np.asarray(raw, dtype=float)
    times = np.asarray(times, dtype=float)
    rate_t = np.array([c["center_time_s"] for c in cycles], dtype=float)
    rates = _rolling_median([c["rate_hz"] for c in cycles], 9)
    nominal = _median(rates)
    thr = np.pi / 4
    evaluated = slips = segments = 0
    filled = raw.copy()
    i = 0
    n = filled.size
    while i < n:
        if np.isfinite(filled[i]):
            i += 1
            continue
        a = i
        while i < n and not np.isfinite(filled[i]):
            i += 1
        if a > 0 and i < n and i - a <= int(np.ceil(0.02 * fs)):
            for k in range(a, i):
                filled[k] = filled[a - 1] + (filled[i] - filled[a - 1]) * (k - a + 1) / (i - a + 1)
    start = 0
    while start < n and np.isfinite(nominal) and nominal > 0:
        while start < n and not np.isfinite(filled[start]):
            start += 1
        end = start
        while end < n and np.isfinite(filled[end]):
            end += 1
        if end - start >= max(8, int(np.ceil(3 * fs / nominal))):
            v = filled[start:end].copy()
            idx = np.arange(v.size) - (v.size - 1) / 2
            avg = v.mean()
            den = np.sum(idx ** 2)
            slope = np.sum(idx * (v - avg)) / den if den else 0.0
            v = v - (avg + slope * idx)
            z = _analytic_signal(v, fs)
            phase = np.unwrap(np.angle(z))
            env = np.abs(z)
            min_env = max(1.0, 0.2 * np.median(env))
            edge = max(2, int(np.ceil(fs * max(0.20, 1.5 / nominal))))
            hw = max(1, int(round(fs / (2 * nominal))))
            tt = times[start:end]
            ref = np.interp(tt, rate_t, rates)
            expected = np.concatenate([[0.0], np.cumsum(np.pi * (ref[:-1] + ref[1:]) / fs)])
            for k in range(edge + hw, v.size - edge - hw):
                a, b = k - hw, k + hw
                if (not np.isfinite(raw[start + k]) or tt[a] < rate_t[0] or tt[b] > rate_t[-1]
                        or env[k] < min_env):
                    continue
                resid = phase[b] - phase[a] - (expected[b] - expected[a])
                if not np.isfinite(resid):
                    continue
                evaluated += 1
                if abs(resid) > thr:
                    slips += 1
            segments += 1
        start = max(end, start + 1)
    frac = slips / evaluated if evaluated >= 8 else np.nan
    return {"index": float(np.clip(100 * (1 - frac / 0.20), 0, 100)) if np.isfinite(frac) else np.nan,
            "slip_fraction": frac, "evaluated_samples": evaluated, "segments": segments}


# ---------------------------------------------------------------------------
# Rolling consistency
# ---------------------------------------------------------------------------

def rolling_consistency(cycles) -> float:
    if len(cycles) < 5:
        return np.nan
    centers = np.array([c["center_time_s"] for c in cycles], dtype=float)
    rates = np.array([c["rate_hz"] for c in cycles], dtype=float)
    exts = np.array([c["half_extent_cents"] for c in cycles], dtype=float)
    vc = _finite(centers)
    if vc.size < 5:
        return np.nan
    t0, t1 = vc.min(), vc.max()
    if not t1 > t0:
        return np.nan
    W, S = 0.50, 0.10
    wins = []
    c = t0 + 0.5 * W
    while c <= t1 - 0.5 * W + 1e-9:
        wins.append(c)
        c += S
    if not wins:
        wins = [0.5 * (t0 + t1)]
    rm, rc, em, ec = [], [], [], []
    for c in wins:
        ind = np.flatnonzero((centers >= c - 0.5 * W) & (centers <= c + 0.5 * W))
        n_exp = max(1, ind.size)
        ok = ind[np.isfinite(rates[ind]) & np.isfinite(exts[ind])]
        if ok.size < max(3, int(np.ceil(0.5 * n_exp))):
            rm.append(np.nan); rc.append(np.nan); em.append(np.nan); ec.append(np.nan)
            continue
        rm.append(_mean(rates[ok])); rc.append(cv_percent(rates[ok]))
        em.append(_mean(exts[ok])); ec.append(cv_percent(exts[ok]))
    inst = []
    for i in range(len(rm)):
        rd = abs(rm[i] - rm[i - 1]) / abs(rm[i]) if i and np.isfinite(rm[i]) and np.isfinite(rm[i - 1]) and abs(rm[i]) > 1e-12 else np.nan
        ed = abs(em[i] - em[i - 1]) / abs(em[i]) if i and np.isfinite(em[i]) and np.isfinite(em[i - 1]) and abs(em[i]) > 1e-12 else np.nan
        terms = [np.clip(rc[i] / 20, 0, 1) * 100 if np.isfinite(rc[i]) else np.nan,
                 np.clip(ec[i] / 35, 0, 1) * 100 if np.isfinite(ec[i]) else np.nan,
                 np.clip(rd / 0.30, 0, 1) * 100 if np.isfinite(rd) else np.nan,
                 np.clip(ed / 0.40, 0, 1) * 100 if np.isfinite(ed) else np.nan]
        s = weighted_mean(terms, [0.35, 0.35, 0.15, 0.15])
        if np.isfinite(s):
            inst.append(float(np.clip(s, 0, 100)))
    return float(100 - np.mean(inst)) if inst else np.nan


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def compute_web_corefm(full_cycles: Sequence[Dict], times, f0_hz,
                       regions: Optional[Sequence[Tuple[float, float]]] = None) -> Dict[str, object]:
    """Web 0.9.9 Core FM from complete-cycle windows and the native F0 track.

    full_cycles : output of cycle_model.full_cycle_measurements.
    times, f0_hz : native tracker frames (unvoiced as NaN or <= 0).
    regions : analysed regions; samples outside them do not enter SampEn or
        phase continuity (they still give filter context).
    """
    out = {"CoreFM_Web099": np.nan, "CoreFM_Web099_Label": "not available",
           "CoreFM_Web099_DynamicStability": np.nan, "CoreFM_Web099_NonlinearRegularity": np.nan,
           "CoreFM_Web099_PhaseContinuity": np.nan, "CoreFM_Web099_RollingConsistency": np.nan,
           "CoreFM_Web099_SampEn_Observed": np.nan, "CoreFM_Web099_SampEn_Reference": np.nan,
           "CoreFM_Web099_SampEn_Excess": np.nan, "CoreFM_Web099_Fragmentation": np.nan,
           "CoreFM_Web099_Cycles": 0}
    cycles = [c for c in full_cycles
              if 2.0 <= c.get("rate_hz", np.nan) <= 15.0 and c.get("shape_support_fraction", 0) >= 0.90]
    cycles.sort(key=lambda c: c["start_time_s"])
    out["CoreFM_Web099_Cycles"] = len(cycles)
    if len(cycles) < 4:
        return out
    times = np.asarray(times, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    f0 = np.where(np.isfinite(f0) & (f0 > 0), f0, np.nan)
    d = np.diff(times)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0 or not np.any(np.isfinite(f0)):
        return out
    fs = 1.0 / float(np.median(d))
    cents = 1200.0 * np.log2(f0 / np.nanmedian(f0))
    component = moving_average_nan(bandpass_vibrato_contour(cents, fs, 3.0, 9.0), 3)
    regions = list(regions or [(times[0], times[-1])])
    scope = np.zeros(times.size, dtype=bool)
    for a, b in regions:
        scope |= (times >= a) & (times <= b)
    comp_s = np.where(scope, component, np.nan)
    raw_s = np.where(scope, cents, np.nan)

    st = stable_cycle_subset(cycles)
    stable = [cycles[i] for i in st["stable_idx"]] if len(st["stable_idx"]) >= 4 else cycles
    s_rates = [c["rate_hz"] for c in stable]
    s_exts = [c["half_extent_cents"] for c in stable]
    cvr, cve = cv_percent(s_rates), cv_percent(s_exts)
    frag = st["fragmentation"]
    dyn = weighted_mean([inverse_score(cvr, 20), inverse_score(cve, 35), inverse_score(frag, 100)],
                        [0.40, 0.35, 0.25])
    ent = calibrated_entropy(comp_s, fs, cycles, times, raw_s)
    se = ent["excess"]
    sampen_score = inverse_score(se, SAMPEN_EXCESS_CAP) if np.isfinite(se) else np.nan
    nonlin = weighted_mean([sampen_score, inverse_score(cvr, 25), inverse_score(cve, 50),
                            inverse_score(local_perturbation_percent(s_rates), 20),
                            inverse_score(local_perturbation_percent(s_exts), 50)],
                           [0.35, 0.20, 0.15, 0.15, 0.15])
    ph = phase_continuity(raw_s, fs, cycles, times)
    roll = rolling_consistency(cycles)
    core = weighted_mean([dyn, nonlin, ph["index"], roll], CORE_WEIGHTS)
    out.update({"CoreFM_Web099": core, "CoreFM_Web099_Label": label_core_fm(core),
                "CoreFM_Web099_DynamicStability": dyn, "CoreFM_Web099_NonlinearRegularity": nonlin,
                "CoreFM_Web099_PhaseContinuity": ph["index"], "CoreFM_Web099_RollingConsistency": roll,
                "CoreFM_Web099_SampEn_Observed": ent["observed"],
                "CoreFM_Web099_SampEn_Reference": ent["reference"],
                "CoreFM_Web099_SampEn_Excess": se, "CoreFM_Web099_Fragmentation": frag})
    return out
