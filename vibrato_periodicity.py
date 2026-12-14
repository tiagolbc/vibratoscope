"""Cycle-to-cycle vibrato periodicity (EXPERIMENTAL, VibratoScope 2.2.0).

Author: Tiago Lima Bicalho Cruz

Status
------
Experimental output. It does not replace or change any other value of the
program and it has not been validated against listener judgements.

Idea
----
Regularity is measured as how well each vibrato cycle repeats the one before
it, in the way a harmonics-to-noise ratio does for glottal cycles.

Definition
----------
x(t) is the F0 contour in cents, band-passed between 0.4 and 4 times the
vibrato rate (keeps harmonics 1 to 3 of the vibrato waveform, removes pitch
drift).  Cycle boundaries b_k are the upward zero crossings of the same
contour band-passed between 0.5 and 1.5 times the vibrato rate.  Cycle k
spans [b_k, b_k+1) and lasts T_k.

For every pair of consecutive valid cycles (k, k+1):

    a = x on [b_k,   b_k   + T_k)   (cycle k)
    b = x on [b_k+1, b_k+1 + T_k)   (the stretch of the same length after it)
    S_raw   = 2<a,b> / (|a|^2 + |b|^2)

    c_k, c_k+1 = cycles k and k+1, each resampled to M points over its own
                 duration (time-normalised)
    S_warp  = 2<c_k,c_k+1> / (|c_k|^2 + |c_k+1|^2)
    S_shape = <c_k,c_k+1> / (|c_k| |c_k+1|)

All segments are sampled at M = 32 points and have their own mean removed.
The lag of the un-warped comparison is LOCAL (T_k, the duration of the first
cycle of the pair), so a slow rate drift costs nothing: only the change from
one cycle to the next counts.

    S                = mean over pairs of S_raw           (periodicity, -1..1)
    index            = 100 * max(S, 0)
    loss_rate        = mean(S_warp  - S_raw)    removed by time-normalisation
    loss_extent      = mean(S_shape - S_warp)   removed by equalising amplitude
    loss_shape_noise = mean(1 - S_shape)        what remains
    1 - S = loss_rate + loss_extent + loss_shape_noise     (exact, no weights)

Reported apart, not part of the index: rate trend and extent trend (%/s),
coverage, number of vibrato runs, cycle and pair counts.

Vibrato presence follows the convention of the dynamics module: a cycle is
vibrato when its half-extent is at least 10 cents (absolute floor) and at
least 0.20 of the median half-extent of the cycles above the floor.

Only numpy and scipy are required (matplotlib only for the optional figure).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, hilbert, sosfiltfilt

DEFINITIONS_VERSION = "experimental-2.2.0"
EXPERIMENTAL_NOTE = (
    "Experimental: cycle-to-cycle periodicity; not validated against listener "
    "judgements; does not replace any other value."
)

DEFAULT_OPTIONS: Dict[str, Any] = {
    "min_half_extent_cents": 10.0,     # absolute floor (dynamics module convention)
    "presence_ratio": 0.20,            # relative floor (dynamics emergence ratio)
    "rate_search_low_hz": 2.5,
    "rate_search_high_hz": 10.0,
    "max_gap_s": 0.08,                 # longer gaps split the contour into runs
    "points_per_cycle": 32,            # M
    "min_pairs": 3,
    "internal_fs_hz": 200.0,           # contours sampled below this are splined up to it
    "wide_band": (0.4, 4.0),           # x rate
    "narrow_band": (0.5, 1.5),         # x rate
    "period_limits": (0.5, 2.0),       # x median period
    "min_band_share": 0.50,
    "edge_guard_periods": 0.5,         # cycles closer than this to a run end are not used
    "envelope_presence_ratio": 0.5,    # vibrato must be present throughout the cycle            # fundamental-band share of the wide-band power
}

SUMMARY_KEYS_NUMERIC = (
    "Periodicity_Index_0_100",
    "Periodicity_S",
    "Periodicity_Loss_Rate",
    "Periodicity_Loss_Extent",
    "Periodicity_Loss_ShapeNoise",
    "Periodicity_Pairs",
    "Periodicity_Cycles",
    "Periodicity_Coverage",
    "Periodicity_Runs",
    "Periodicity_AnalysableSpan_s",
    "Periodicity_RateTrend_pct_per_s",
    "Periodicity_ExtentTrend_pct_per_s",
)
SUMMARY_KEYS_TEXT = (
    "Periodicity_ExperimentalNote",
    "Periodicity_Status",
    "Periodicity_DefinitionsVersion",
)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 2, pad_s: float = 0.3) -> np.ndarray:
    hi = min(float(hi), 0.45 * fs)
    lo = max(float(lo), 1e-3)
    if not hi > lo * 1.05:
        return np.full_like(x, np.nan)
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    padlen = int(min(len(x) - 1, max(3 * (2 * len(sos) + 1), round(pad_s * fs))))
    if padlen < 1:
        return np.full_like(x, np.nan)
    return sosfiltfilt(sos, x, padtype="odd", padlen=padlen)


def _sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(2.0 * np.dot(a, b) / (np.dot(a, a) + np.dot(b, b) + 1e-300))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-300))


def _to_cents(values: np.ndarray, unit: str) -> np.ndarray:
    v = np.asarray(values, dtype=float).copy()
    if str(unit).lower().startswith("c"):
        return v
    bad = ~np.isfinite(v) | (v <= 0)
    v[bad] = np.nan
    if np.all(bad):
        return v
    ref = float(np.nanmedian(v))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1200.0 * np.log2(v / ref)


def _split_runs(t: np.ndarray, c: np.ndarray, max_gap_s: float, fs_internal: float) -> List[Dict[str, Any]]:
    """Uniformly resampled voiced runs. NaN frames and time gaps longer than
    max_gap_s split runs; shorter gaps are bridged by the interpolation."""
    ok = np.isfinite(t) & np.isfinite(c)
    t, c = t[ok], c[ok]
    if t.size < 4:
        return []
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, c = t[keep], c[keep]
    if t.size < 4:
        return []
    dt = float(np.median(np.diff(t)))
    gap = max(float(max_gap_s), 1.5 * dt)
    cut = np.where(np.diff(t) > gap)[0]
    starts = np.concatenate([[0], cut + 1])
    ends = np.concatenate([cut + 1, [t.size]])
    fs_in = 1.0 / dt
    runs = []
    for s, e in zip(starts, ends):
        ts, cs = t[s:e], c[s:e]
        if ts.size < 4 or ts[-1] - ts[0] < 0.25:
            continue
        if fs_in > 2.0 * fs_internal:
            # Too dense: average blocks down to between fs_internal and 2 fs_internal.
            q = int(fs_in // fs_internal)
            tu0 = np.arange(ts[0], ts[-1] + 0.5 * dt, dt)
            cu0 = np.interp(tu0, ts, cs)
            n = (tu0.size // q) * q
            tu = tu0[:n].reshape(-1, q).mean(1)
            cu = cu0[:n].reshape(-1, q).mean(1)
            fs = fs_in / q
        elif fs_in >= fs_internal:
            fs = fs_in
            tu = ts[0] + np.arange(int(np.floor((ts[-1] - ts[0]) * fs + 1e-9)) + 1) / fs
            cu = np.interp(tu, ts, cs)
        else:
            fs = float(fs_internal)
            tu = ts[0] + np.arange(int(np.floor((ts[-1] - ts[0]) * fs + 1e-9)) + 1) / fs
            cu = CubicSpline(ts, cs)(tu)
        if tu.size < 16:
            continue
        runs.append({"t": tu, "x": cu - np.median(cu), "fs": float(fs)})
    return runs


def _estimate_rate(runs: List[Dict[str, Any]], lo: float, hi: float) -> float:
    """Vibrato rate (Hz): peak of the summed power spectrum of the runs."""
    df = 0.01
    freqs = np.arange(lo - 0.5, hi + 0.5 + df / 2, df)
    power = np.zeros_like(freqs)
    used = False
    for r in runs:
        x, fs = r["x"], r["fs"]
        n = x.size
        if n / fs < 0.4:
            continue
        tt = np.arange(n) / fs
        x = x - np.polyval(np.polyfit(tt, x, 1), tt)
        y = _bandpass(x, fs, 2.0, 12.0)
        if not np.all(np.isfinite(y)):
            continue
        w = np.hanning(n)
        nfft = int(2 ** np.ceil(np.log2(max(fs / df, n))))
        spec = np.abs(np.fft.rfft(y * w, nfft)) ** 2 / fs
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
        power += np.interp(freqs, f, spec)
        used = True
    if not used or not np.any(power > 0):
        return np.nan
    m = (freqs >= lo) & (freqs <= hi)
    idx = np.where(m)[0]
    k = idx[int(np.argmax(power[idx]))]
    if k <= idx[0] or k >= idx[-1]:
        # Maximum on the edge of the search band: no spectral peak inside it.
        return np.nan
    a, b, c = power[k - 1], power[k], power[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float(freqs[k] + d * df)


def _segment(runs: List[Dict[str, Any]], fv: float, opts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Filter each run and cut it into cycles at upward zero crossings."""
    M = int(opts["points_per_cycle"])
    grid = (np.arange(M) + 0.5) / M
    wlo, whi = opts["wide_band"]
    nlo, nhi = opts["narrow_band"]
    out = []
    for r in runs:
        t, x, fs = r["t"], r["x"], r["fs"]
        seg = {"t": t, "fs": fs, "wide": None, "b": np.array([]), "T": np.array([]),
               "A": np.array([]), "emin": np.array([]), "cyc": np.zeros((0, M)), "nb_power": np.array([]), "wb_power": np.array([])}
        out.append(seg)
        if (t[-1] - t[0]) < 2.0 / fv:
            continue
        pad = 1.5 / fv
        wide = _bandpass(x, fs, wlo * fv, whi * fv, pad_s=pad)
        narrow = _bandpass(x, fs, nlo * fv, nhi * fv, pad_s=pad)
        if not (np.all(np.isfinite(wide)) and np.all(np.isfinite(narrow))):
            continue
        seg["wide"] = wide
        seg["narrow"] = narrow
        i = np.where((narrow[:-1] < 0) & (narrow[1:] >= 0))[0]
        if i.size < 2:
            continue
        b = t[i] + (0.0 - narrow[i]) / (narrow[i + 1] - narrow[i]) / fs
        # Edge guard: the filters are not reliable within half a period of a run end.
        g = float(opts["edge_guard_periods"]) / fv
        b = b[(b >= t[0] + g) & (b <= t[-1] - g)]
        if b.size < 2:
            continue
        env = np.abs(hilbert(narrow))
        j = np.searchsorted(t, b)
        emin = np.array([env[j[k]:max(j[k + 1], j[k] + 1)].min() for k in range(b.size - 1)])
        T = np.diff(b)
        f = CubicSpline(t, wide)
        fn = CubicSpline(t, narrow)
        cyc = np.array([f(b[k] + grid * T[k]) for k in range(T.size)])
        ncyc = np.array([fn(b[k] + grid * T[k]) for k in range(T.size)])
        seg.update(b=b, T=T, cyc=cyc, emin=emin, A=0.5 * (cyc.max(1) - cyc.min(1)), f=f,
                   wb_power=np.mean((cyc - cyc.mean(1, keepdims=True)) ** 2, axis=1),
                   nb_power=np.mean((ncyc - ncyc.mean(1, keepdims=True)) ** 2, axis=1))
    return out


def _validate(segs: List[Dict[str, Any]], fv: float, opts: Dict[str, Any]) -> None:
    floor = float(opts["min_half_extent_cents"])
    plo, phi = opts["period_limits"]
    allA = np.concatenate([s["A"] for s in segs]) if segs else np.array([])
    allT = np.concatenate([s["T"] for s in segs]) if segs else np.array([])
    plaus = (allT > plo / fv) & (allT < phi / fv)
    above = allA[plaus & (allA >= floor)]
    thr = floor
    if above.size:
        thr = max(floor, float(opts["presence_ratio"]) * float(np.median(above)))
    for s in segs:
        s["ok"] = ((s["T"] > plo / fv) & (s["T"] < phi / fv) & (s["A"] >= thr)
                   & (s["emin"] >= float(opts["envelope_presence_ratio"]) * thr))
        s["above_floor"] = s["A"] >= floor


def _empty_result(status: str) -> Dict[str, Any]:
    return {
        "status": status,
        "index": np.nan, "S": np.nan,
        "loss_rate": np.nan, "loss_extent": np.nan, "loss_shape_noise": np.nan,
        "pairs": 0, "cycles": 0, "cycles_total": 0,
        "coverage": np.nan, "runs": 0, "voiced_runs": 0,
        "rate_trend_pct_per_s": np.nan, "extent_trend_pct_per_s": np.nan,
        "rate_hz": np.nan, "half_extent_cents": np.nan, "band_share": np.nan,
        "analysable_span_s": np.nan,
        "definitions_version": DEFINITIONS_VERSION,
        "detail": None,
    }


# ----------------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------------
def analyze_periodicity(times_s: Sequence[float], values: Sequence[float], unit: str = "hz",
                        options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Cycle-to-cycle periodicity of one F0 track.

    times_s : frame times (s). Unvoiced frames may be NaN or simply missing.
    values  : F0 in Hz (unit="hz") or a contour in cents (unit="cents").
    Returns a dict; ``status`` is "ok" when the index is a number, otherwise the
    numeric fields are NaN and ``status`` says why.
    """
    opts = dict(DEFAULT_OPTIONS)
    if options:
        opts.update(options)
    try:
        t = np.asarray(times_s, dtype=float).ravel()
        v = np.asarray(values, dtype=float).ravel()
    except Exception:
        return _empty_result("invalid_input")
    if t.size != v.size or t.size < 8:
        return _empty_result("too_short")
    c = _to_cents(v, unit)
    runs = _split_runs(t, c, float(opts["max_gap_s"]), float(opts["internal_fs_hz"]))
    if not runs:
        return _empty_result("too_short")

    lo, hi = float(opts["rate_search_low_hz"]), float(opts["rate_search_high_hz"])
    fv = _estimate_rate(runs, lo, hi)
    res = _empty_result("no_vibrato_detected")
    res["voiced_runs"] = len(runs)
    if not np.isfinite(fv):
        res["status"] = "no_vibrato_detected: no spectral peak between %.1f and %.1f Hz" % (lo, hi)
        return res

    segs = _segment(runs, fv, opts)
    _validate(segs, fv, opts)
    Tv = np.concatenate([s["T"][s["ok"]] for s in segs])
    if Tv.size >= 3:
        # Second pass: bands relative to the median cycle rate.
        fv2 = float(1.0 / np.median(Tv))
        if lo <= fv2 <= hi and abs(fv2 - fv) / fv > 0.01:
            fv = fv2
            segs = _segment(runs, fv, opts)
            _validate(segs, fv, opts)

    M = int(opts["points_per_cycle"])
    grid = (np.arange(M) + 0.5) / M
    pair_t, s_raw, s_warp, s_shape = [], [], [], []
    cyc_t, cyc_T, cyc_A, cyc_norm = [], [], [], []
    n_total = 0
    covered = 0.0
    span = 0.0
    vib_runs = 0
    nb_p = 0.0
    wb_p = 0.0
    any_above_floor = False
    for s in segs:
        T, ok, b = s["T"], s.get("ok", np.array([], bool)), s["b"]
        n_total += int(T.size)
        if T.size == 0:
            continue
        any_above_floor |= bool(np.any(s["above_floor"]))
        span += float(b[-1] - b[0])
        covered += float(np.sum(T[ok]))
        edges = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
        vib_runs += int(np.sum(edges == 1))
        # Band share over the whole analysable span (not only the accepted
        # cycles, which would be a biased selection in noise).
        nb_p += float(np.sum(s["nb_power"] * T))
        wb_p += float(np.sum(s["wb_power"] * T))
        f = s["f"]
        for k in np.where(ok)[0]:
            cyc_t.append(b[k] + 0.5 * T[k]); cyc_T.append(T[k]); cyc_A.append(s["A"][k])
            ck = s["cyc"][k] - s["cyc"][k].mean()
            cyc_norm.append(ck)
        for k in range(T.size - 1):
            if not (ok[k] and ok[k + 1]):
                continue
            # Un-warped comparison with a LOCAL lag: cycle k against the stretch
            # of the same duration that follows it.
            a0 = s["cyc"][k]
            a1 = f(b[k + 1] + grid * T[k])
            a0 = a0 - a0.mean(); a1 = a1 - a1.mean()
            c0 = a0
            c1 = s["cyc"][k + 1] - s["cyc"][k + 1].mean()
            s_raw.append(_sim(a0, a1)); s_warp.append(_sim(c0, c1)); s_shape.append(_cos(c0, c1))
            pair_t.append(b[k + 1])

    cyc_T = np.asarray(cyc_T); cyc_A = np.asarray(cyc_A); cyc_t = np.asarray(cyc_t)
    res.update(cycles=int(cyc_T.size), cycles_total=int(n_total), pairs=int(len(s_raw)),
               runs=int(vib_runs), analysable_span_s=float(span) if span > 0 else np.nan)
    res["coverage"] = float(min(1.0, covered / span)) if span > 0 else np.nan
    if cyc_T.size:
        res["rate_hz"] = float(1.0 / np.mean(cyc_T))
        res["half_extent_cents"] = float(np.mean(cyc_A))
    if wb_p > 0:
        res["band_share"] = float(nb_p / wb_p)
    res["detail"] = {
        "segments": [{"t": s["t"], "wide": s["wide"], "boundaries": s["b"], "ok": s.get("ok")} for s in segs],
        "pair_times": np.asarray(pair_t), "pair_S": np.asarray(s_raw),
        "pair_S_warp": np.asarray(s_warp), "pair_S_shape": np.asarray(s_shape),
        "cycle_times": cyc_t, "cycle_T": cyc_T, "cycle_A": cyc_A,
        "cycles_normalised": np.asarray(cyc_norm), "rate_used_hz": fv,
    }
    if cyc_T.size == 0:
        if any_above_floor:
            res["status"] = "no_vibrato_detected: no plausible vibrato cycle"
        else:
            res["status"] = ("no_vibrato_detected: half-extent below %.0f cents"
                             % float(opts["min_half_extent_cents"]))
        res["coverage"] = 0.0 if span > 0 else np.nan
        return res
    if np.isfinite(res["band_share"]) and res["band_share"] < float(opts["min_band_share"]):
        res["status"] = ("no_vibrato_detected: oscillation not concentrated at one rate "
                         "(noise-like; fundamental-band share %.2f)" % res["band_share"])
        return res
    if len(s_raw) < int(opts["min_pairs"]):
        res["status"] = "too_few_cycle_pairs: %d valid pair(s), %d required" % (len(s_raw), int(opts["min_pairs"]))
        return res

    S = float(np.mean(s_raw)); Sw = float(np.mean(s_warp)); Sh = float(np.mean(s_shape))
    res["S"] = S
    res["loss_rate"] = Sw - S
    res["loss_extent"] = Sh - Sw
    res["loss_shape_noise"] = 1.0 - Sh
    res["index"] = 100.0 * max(S, 0.0)
    if cyc_T.size >= 4 and (cyc_t[-1] - cyc_t[0]) > 0:
        rate = 1.0 / cyc_T
        res["rate_trend_pct_per_s"] = float(100.0 * np.polyfit(cyc_t, rate, 1)[0] / np.mean(rate))
        res["extent_trend_pct_per_s"] = float(100.0 * np.polyfit(cyc_t, cyc_A, 1)[0] / np.mean(cyc_A))
    res["status"] = "ok"
    return res


def periodicity_empty_dict(status: str = "not_computed") -> Dict[str, Any]:
    return {
        "Periodicity_ExperimentalNote": EXPERIMENTAL_NOTE,
        "Periodicity_Index_0_100": np.nan,
        "Periodicity_S": np.nan,
        "Periodicity_Loss_Rate": np.nan,
        "Periodicity_Loss_Extent": np.nan,
        "Periodicity_Loss_ShapeNoise": np.nan,
        "Periodicity_Pairs": np.nan,
        "Periodicity_Cycles": np.nan,
        "Periodicity_Coverage": np.nan,
        "Periodicity_Runs": np.nan,
        "Periodicity_AnalysableSpan_s": np.nan,
        "Periodicity_RateTrend_pct_per_s": np.nan,
        "Periodicity_ExtentTrend_pct_per_s": np.nan,
        "Periodicity_Status": status,
        "Periodicity_DefinitionsVersion": DEFINITIONS_VERSION,
    }


def periodicity_result_to_dict(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = periodicity_empty_dict()
    if not isinstance(result, dict):
        return out

    def num(key):
        try:
            val = float(result.get(key, np.nan))
        except Exception:
            val = np.nan
        return val

    out.update({
        "Periodicity_Index_0_100": num("index"),
        "Periodicity_S": num("S"),
        "Periodicity_Loss_Rate": num("loss_rate"),
        "Periodicity_Loss_Extent": num("loss_extent"),
        "Periodicity_Loss_ShapeNoise": num("loss_shape_noise"),
        "Periodicity_Pairs": num("pairs"),
        "Periodicity_Cycles": num("cycles"),
        "Periodicity_Coverage": num("coverage"),
        "Periodicity_Runs": num("runs"),
        "Periodicity_AnalysableSpan_s": num("analysable_span_s"),
        "Periodicity_RateTrend_pct_per_s": num("rate_trend_pct_per_s"),
        "Periodicity_ExtentTrend_pct_per_s": num("extent_trend_pct_per_s"),
        "Periodicity_Status": str(result.get("status", "not_computed")),
    })
    return out


def combine_periodicity_summaries(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine the Periodicity_* summaries of separately analysed regions.

    S and the three losses are averaged with the number of pairs as weight, so
    the result is the mean over all pairs; cycles are never paired across
    regions because each region was analysed on its own.  Counts are summed,
    coverage is weighted by analysable span, trends by number of pairs.
    """
    rows = [d for d in summaries if isinstance(d, dict)]
    out = periodicity_empty_dict()
    if not rows:
        return out
    if len(rows) == 1:
        out.update({k: rows[0].get(k, out[k]) for k in out})
        return out

    def col(key):
        vals = []
        for d in rows:
            try:
                vals.append(float(d.get(key, np.nan)))
            except Exception:
                vals.append(np.nan)
        return np.asarray(vals, dtype=float)

    def total(key):
        v = col(key)
        return float(np.nansum(v)) if np.any(np.isfinite(v)) else np.nan

    pairs = col("Periodicity_Pairs")
    S = col("Periodicity_S")
    scored = np.isfinite(S) & np.isfinite(pairs) & (pairs > 0)
    out["Periodicity_Cycles"] = total("Periodicity_Cycles")
    out["Periodicity_Runs"] = total("Periodicity_Runs")
    span = col("Periodicity_AnalysableSpan_s")
    cov = col("Periodicity_Coverage")
    m = np.isfinite(span) & np.isfinite(cov) & (span > 0)
    if np.any(m):
        out["Periodicity_AnalysableSpan_s"] = float(np.sum(span[m]))
        out["Periodicity_Coverage"] = float(np.sum(span[m] * cov[m]) / np.sum(span[m]))
    if not np.any(scored):
        out["Periodicity_Pairs"] = total("Periodicity_Pairs")
        out["Periodicity_Status"] = "no_region_scored: " + " | ".join(
            str(d.get("Periodicity_Status", "")) for d in rows)
        return out
    w = pairs[scored]
    out["Periodicity_Pairs"] = float(np.sum(w))
    for key in ("Periodicity_S", "Periodicity_Loss_Rate", "Periodicity_Loss_Extent", "Periodicity_Loss_ShapeNoise"):
        out[key] = float(np.sum(w * col(key)[scored]) / np.sum(w))
    out["Periodicity_Index_0_100"] = 100.0 * max(out["Periodicity_S"], 0.0)
    for key in ("Periodicity_RateTrend_pct_per_s", "Periodicity_ExtentTrend_pct_per_s"):
        v = col(key)
        mm = scored & np.isfinite(v)
        out[key] = float(np.sum(pairs[mm] * v[mm]) / np.sum(pairs[mm])) if np.any(mm) else np.nan
    n_ok = int(np.sum(scored))
    out["Periodicity_Status"] = "ok" if n_ok == len(rows) else "ok (%d of %d regions scored)" % (n_ok, len(rows))
    return out


# ----------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------
def plot_periodicity_panel(result: Optional[Dict[str, Any]], filename: str = "", save_path: Optional[str] = None,
                           summary: Optional[Dict[str, Any]] = None, show_figure: bool = False) -> str:
    """Report figure (dark style of the other VibratoScope report pages).

    result  : output of analyze_periodicity (the region shown in the panels).
    summary : optional Periodicity_* dict for the numbers (for several regions
              it is the pair-weighted combination; the panels then show the
              region with most pairs).
    """
    import os
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    BG, PANEL, TEXT, SUB, GRID, SPINE, MUTED = "#07111f", "#0a1728", "#edf4ff", "#b7c9e6", "#35506d", "#365f8a", "#94a3b8"
    C_RATE, C_EXT, C_SHAPE, C_KEEP, C_SIM = "#f77f00", "#00b4d8", "#a78bfa", "#2a9d8f", "#f4a261"

    if summary is None:
        summary = periodicity_result_to_dict(result)
    detail = result.get("detail") if isinstance(result, dict) else None

    def val(key):
        try:
            return float(summary.get(key, np.nan))
        except Exception:
            return np.nan

    def fmt(v, d=1):
        return ("%." + str(d) + "f") % v if np.isfinite(v) else "N/A"

    def style(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor(PANEL)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=TEXT, pad=9)
        ax.set_xlabel(xlabel, fontsize=8.8, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=8.8, color=TEXT)
        ax.tick_params(axis="both", labelsize=8.0, colors=TEXT)
        ax.grid(alpha=0.34, color=GRID, linewidth=0.8, linestyle="--")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(SPINE)
            sp.set_linewidth(0.9)

    def legend(ax, handles=None, labels=None, **kw):
        leg = ax.legend(handles, labels, **kw) if handles is not None else ax.legend(**kw)
        if leg is not None:
            leg.get_frame().set_facecolor("#0d1d31"); leg.get_frame().set_edgecolor("#3a638d"); leg.get_frame().set_alpha(0.94)
            for txt in leg.get_texts():
                txt.set_color(TEXT)

    base_name = os.path.basename(filename) if filename else ""
    if len(base_name) > 90:
        base_name = base_name[:43] + " ... " + base_name[-42:]

    fig = plt.figure(figsize=(18.5, 11.4), facecolor=BG)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.05], hspace=0.36, wspace=0.24)
    fig.subplots_adjust(left=0.05, right=0.955, top=0.865, bottom=0.075)
    fig.text(0.5, 0.968, "Cycle-to-cycle periodicity (Experimental)", ha="center", va="top", fontsize=18,
             fontweight="bold", color=TEXT)
    if base_name:
        fig.text(0.5, 0.931, base_name, ha="center", va="top", fontsize=11.5, color=SUB)
    fig.text(0.05, 0.968, "\u223f  VibratoScope", ha="left", va="top", fontsize=12.5, fontweight="bold", color="#dbeafe")

    index, S = val("Periodicity_Index_0_100"), val("Periodicity_S")
    l_rate, l_ext, l_shape = val("Periodicity_Loss_Rate"), val("Periodicity_Loss_Extent"), val("Periodicity_Loss_ShapeNoise")
    status = str(summary.get("Periodicity_Status", "not_computed"))

    # (a) contour, boundaries and pair similarity
    ax1 = fig.add_subplot(gs[0, :])
    style(ax1, "Vibrato contour, cycle boundaries and similarity of each cycle to the next",
          "Time (s)", "F0 contour, band 0.4-4 x vibrato rate (cents)")
    drawn = False
    if detail:
        first = True
        for seg in detail.get("segments", []):
            if seg.get("wide") is None:
                continue
            ax1.plot(seg["t"], seg["wide"], color=C_EXT, linewidth=1.2, label="contour" if first else None, zorder=3)
            b, ok = np.asarray(seg.get("boundaries", [])), seg.get("ok")
            for k in range(max(0, b.size - 1)):
                if ok is not None and k < len(ok) and ok[k]:
                    ax1.axvspan(b[k], b[k + 1], color=C_KEEP, alpha=0.10, linewidth=0, zorder=1)
            for k, bb in enumerate(b):
                ax1.axvline(bb, color=MUTED, linewidth=0.6, alpha=0.75, zorder=2,
                            label="cycle boundary (upward zero crossing)" if (first and k == 0) else None)
            first = False
            drawn = True
    if drawn:
        ax1b = ax1.twinx()
        pt, ps = np.asarray(detail.get("pair_times", [])), np.asarray(detail.get("pair_S", []))
        if pt.size:
            # Break the line where consecutive pairs are not adjacent (interruption).
            ct = np.asarray(detail.get("cycle_T", []))
            step = 1.6 * float(np.median(ct)) if ct.size else np.inf
            brk = np.where(np.diff(pt) > step)[0] + 1
            pt = np.insert(pt, brk, np.nan); ps = np.insert(ps, brk, np.nan)
            ax1b.plot(pt, ps, "o-", color=C_SIM, markersize=4.5, linewidth=1.0, label="pair similarity S (cycle vs next)", zorder=4)
        lo = min(0.0, float(np.nanmin(ps)) - 0.05) if ps.size else 0.0
        ax1b.set_ylim(lo, 1.25)
        ax1b.set_ylabel("Pair similarity S (-1 to 1; 1 = identical cycles)", fontsize=8.8, color=C_SIM)
        ax1b.tick_params(axis="y", labelsize=8.0, colors=C_SIM)
        for sp in ax1b.spines.values():
            sp.set_color(SPINE)
        h1, n1 = ax1.get_legend_handles_labels(); h2, n2 = ax1b.get_legend_handles_labels()
        import matplotlib.patches as mpatches
        h1.append(mpatches.Patch(color=C_KEEP, alpha=0.25)); n1.append("accepted vibrato cycle")
        legend(ax1, h1 + h2, n1 + n2, loc="upper right", fontsize=7.5, ncol=4)
        ymax = max(1.0, float(np.max(np.abs(ax1.get_ylim()))))
        ax1.set_ylim(-ymax, 1.45 * ymax)
    else:
        ax1.text(0.5, 0.5, "No contour available (" + status + ")", transform=ax1.transAxes, ha="center", va="center",
                 color=MUTED, fontsize=9.5)

    # (b) overlaid time-normalised cycles
    ax2 = fig.add_subplot(gs[1, 0])
    style(ax2, "Accepted cycles, time-normalised and overlaid", "Position in cycle (fraction of cycle duration)",
          "F0 deviation from cycle mean (cents)")
    cyc = np.asarray(detail.get("cycles_normalised", [])) if detail else np.zeros((0, 0))
    if cyc.ndim == 2 and cyc.shape[0] > 0:
        M = cyc.shape[1]
        ph = (np.arange(M) + 0.5) / M
        n = cyc.shape[0]
        for k in range(n):
            ax2.plot(ph, cyc[k], color=plt.cm.viridis(0.15 + 0.8 * k / max(n - 1, 1)), linewidth=0.9, alpha=0.75)
        ax2.plot(ph, np.median(cyc, axis=0), color="white", linewidth=2.0, label="median cycle")
        ax2.set_xlim(0, 1)
        legend(ax2, loc="upper right", fontsize=7.5)
        ax2.text(0.03, 0.04, "%d cycles; colour runs from first (dark) to last (light)" % n, transform=ax2.transAxes,
                 ha="left", va="bottom", fontsize=7.6, color=SUB)
    else:
        ax2.text(0.5, 0.5, "No accepted vibrato cycle", transform=ax2.transAxes, ha="center", va="center",
                 color=MUTED, fontsize=9.5)

    # (c) loss budget
    ax3 = fig.add_subplot(gs[1, 1])
    style(ax3, "Irregularity budget: 100 = index + three losses", "", "Share of 100 points")
    if np.isfinite(S):
        parts = [("Periodicity index", max(100.0 * S, 0.0), C_KEEP),
                 ("Rate loss", max(100.0 * l_rate, 0.0), C_RATE),
                 ("Extent loss", max(100.0 * l_ext, 0.0), C_EXT),
                 ("Shape + noise loss", max(100.0 * l_shape, 0.0), C_SHAPE)]
        bottom = 0.0
        for name, h, colour in parts:
            ax3.bar([0], [h], bottom=[bottom], width=0.5, color=colour, edgecolor=BG, linewidth=0.8, label=name, zorder=3)
            bottom += h
        ax3.set_xlim(-0.6, 1.9)
        ax3.set_ylim(0, 108)
        ax3.set_xticks([])
        ax3.text(0, max(parts[0][1] / 2.0, 4.0), fmt(index, 1), ha="center", va="center", fontsize=17, fontweight="bold",
                 color="white", zorder=5)
        lines = ["Index   %s" % fmt(index, 1),
                 "Rate loss   %s" % fmt(100 * l_rate, 2),
                 "Extent loss   %s" % fmt(100 * l_ext, 2),
                 "Shape + noise loss   %s" % fmt(100 * l_shape, 2)]
        for i, (line, colour) in enumerate(zip(lines, [C_KEEP, C_RATE, C_EXT, C_SHAPE])):
            ax3.text(0.45, 0.62 - 0.105 * i, line, transform=ax3.transAxes, ha="left", va="center", fontsize=10.0,
                     fontweight="bold", color=colour)
        ax3.text(0.45, 0.17, "losses in points\n(100 x loss)", transform=ax3.transAxes, ha="left", va="center",
                 fontsize=7.6, color=SUB)
        ax3.grid(axis="x", visible=False)
    else:
        ax3.set_xticks([]); ax3.set_yticks([])
        ax3.text(0.5, 0.5, "Not computed\n" + textwrap.fill(status, 44), transform=ax3.transAxes, ha="center",
                 va="center", color=MUTED, fontsize=9.5)

    # (d) text card
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor(PANEL)
    ax4.set_xticks([]); ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_color(SPINE); sp.set_linewidth(0.9)
    ax4.set_title("Experimental measure: how to read it", fontsize=10.8, fontweight="bold", color=TEXT, pad=9)
    half_extent = float(result.get("half_extent_cents", np.nan)) if isinstance(result, dict) else np.nan
    rate = float(result.get("rate_hz", np.nan)) if isinstance(result, dict) else np.nan
    y = 0.955
    ax4.text(0.04, y, "EXPERIMENTAL", transform=ax4.transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold",
             color=C_SIM)
    y -= 0.062
    intro = ("Not validated against listener judgements. It does not replace any other value of the report. "
             "The index says how well each vibrato cycle repeats the one before it (100 = identical cycles).")
    ax4.text(0.04, y, textwrap.fill(intro, 66), transform=ax4.transAxes, ha="left", va="top", fontsize=8.0, color=TEXT,
             linespacing=1.3)
    y -= 0.175
    for head, colour, body in (
        ("Rate loss", C_RATE, "what is lost because consecutive cycles differ in duration (removed when each "
                              "cycle is time-normalised)."),
        ("Extent loss", C_EXT, "what is lost because consecutive cycles differ in size (removed when their "
                               "amplitudes are equalised). Small by construction."),
        ("Shape + noise loss", C_SHAPE, "what remains: change of the cycle shape and F0 noise."),
    ):
        ax4.text(0.04, y, head, transform=ax4.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color=colour)
        ax4.text(0.04, y - 0.042, textwrap.fill(body, 66), transform=ax4.transAxes, ha="left", va="top", fontsize=7.8,
                 color=TEXT, linespacing=1.25)
        y -= 0.125
    facts = [
        "Pairs of cycles: %s    Cycles: %s    Vibrato runs: %s" % (
            fmt(val("Periodicity_Pairs"), 0), fmt(val("Periodicity_Cycles"), 0), fmt(val("Periodicity_Runs"), 0)),
        "Coverage of the analysable span: %s %%" % fmt(100 * val("Periodicity_Coverage"), 0),
        "Mean rate: %s Hz    Mean half-extent: %s cents" % (fmt(rate, 2), fmt(half_extent, 1)),
        "Trends, not in the index: rate %s %%/s, half-extent %s %%/s" % (
            fmt(val("Periodicity_RateTrend_pct_per_s"), 1), fmt(val("Periodicity_ExtentTrend_pct_per_s"), 1)),
        "Status: " + status,
    ]
    y -= 0.01
    for line in facts:
        wrapped = textwrap.fill(line, 68)
        ax4.text(0.04, y, wrapped, transform=ax4.transAxes, ha="left", va="top", fontsize=7.8, color=SUB, linespacing=1.25)
        y -= 0.047 * (wrapped.count("\n") + 1)
    ax4.text(0.96, 0.952, "definitions: " + DEFINITIONS_VERSION, transform=ax4.transAxes, ha="right", va="top",
             fontsize=7.0, color=MUTED)

    if save_path is None:
        save_path = "periodicity.png"
    fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor())
    if show_figure:
        plt.show()
    else:
        plt.close(fig)
    return save_path
