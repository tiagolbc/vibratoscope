"""Regression checks for the 2.2.0 audit of the cycle and regularity measures.

Author: Tiago Lima Bicalho Cruz

One check per corrected defect of core.py, cycle_model.py, regularity.py,
filters.py and f0_noise_floor.py. Every check runs the program functions on a
synthetic contour whose true value is known and asserts the corrected number.
The cycle pipeline below uses the same calls and default options as the
desktop analysis.

Run:  python tests/audit_2_2_cycle_regularity.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import core  # noqa: E402
import filters  # noqa: E402
import regularity  # noqa: E402
import utils  # noqa: E402
from cycle_model import (  # noqa: E402
    full_cycle_jitter_metrics,
    full_cycle_measurements,
    half_cycles_from_params,
    summarize_full_cycles,
)
from f0_noise_floor import noise_floor_for_regions, tracker_noise_floor  # noqa: E402

warnings.simplefilter("ignore")
FS = 100.0
TRACK_FS = 200.0


# ----------------------------------------------------------------------
# Signals of known truth
# ----------------------------------------------------------------------

def _sine(rate=5.5, ext=50.0, dur=4.0):
    t = np.arange(0.0, dur, 1.0 / TRACK_FS)
    return t, ext * np.cos(2.0 * np.pi * rate * t)


def _jittered(rate=5.5, ext=50.0, ncyc=40, cv=0.05, seed=0):
    """Cycle k is one cosine period of length T_k = T0 (1 + cv N(0, 1)), peak to peak."""
    rng = np.random.default_rng(seed)
    T = (1.0 / rate) * (1.0 + cv * rng.standard_normal(ncyc))
    edges = np.concatenate([[0.0], np.cumsum(T)])
    t = np.arange(0.0, edges[-1], 1.0 / TRACK_FS)
    k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, ncyc - 1)
    return t, ext * np.cos(2.0 * np.pi * (t - edges[k]) / T[k]), T


def _true_same_anchor_jitter(T):
    """Peak-anchored periods are T_k, trough-anchored (T_k + T_k+1) / 2; two edge cycles dropped."""
    def jit(x):
        return 100.0 * np.mean(np.abs(np.diff(x))) / np.mean(x)
    return 0.5 * (jit(T[2:-2]) + jit(0.5 * (T[:-1] + T[1:])[2:-2]))


def _skewed(a, dur=6.0, rate=5.5, ext=50.0):
    """ext [sin x + a sin 2x]: periodic, smooth, unequal rise and fall; returns true asymmetry (%)."""
    t = np.arange(0.0, dur, 1.0 / TRACK_FS)
    x = 2.0 * np.pi * rate * t
    xf = np.linspace(0.0, 2.0 * np.pi, 400001)
    w = np.sin(xf) + a * np.sin(2.0 * xf)
    up = ((xf[np.argmax(w)] - xf[np.argmin(w)]) % (2.0 * np.pi)) / (2.0 * np.pi)
    return t, ext * (np.sin(x) + a * np.sin(2.0 * x)), 100.0 * (2.0 * up - 1.0)


def _triangle(rise, dur=6.0, rate=5.5, ext=50.0):
    t = np.arange(0.0, dur, 1.0 / TRACK_FS)
    u = (rate * t) % 1.0
    return t, ext * np.where(u < 1 - rise, 1 - 2 * u / (1 - rise), -1 + 2 * (u - (1 - rise)) / rise)


def _hz(cents, ref=220.0):
    return ref * 2.0 ** (np.asarray(cents, dtype=float) / 1200.0)


def _pipeline(t, cents):
    """Desktop call chain with the default analysis options."""
    tu, cu = utils.resample_to_uniform_time(t, cents, new_sr=int(FS), method="linear")
    cu = cu - np.nanmedian(cu)
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4,
                                              median_kernel_size=0)
    _, _, _, ext, tv, rv, idx = core.detect_vibrato_cycles(
        tu, cu, filt, prominence=5.0, distance=5, smoothing_window=3,
        extent_mode="hoe", extent_source="raw", rhe_window_size=5)
    params = core.compute_cycle_parameters(tv, rv, ext, idx)
    params = core.filter_vibrato_cycles(params, 10.0, 300.0, 2.0, 15.0)
    params, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0)
    full = full_cycle_measurements(half_cycles_from_params(params), tu, cu)
    return params, full, summarize_full_cycles(full), idx


def _reg(t, cents, **kw):
    """Regularity layer with the arguments used by the desktop analysis."""
    return regularity.analyze_vibrato_regularity(
        t, _hz(cents), resample_method="linear", resample_fs=kw.pop("resample_fs", 100.0),
        lowpass_cutoff_hz=20.0, lowpass_order=4, min_rate_hz=2.0, max_rate_hz=15.0,
        peak_prominence_cents=12.0, min_extent_cents=12.0, sampen_m=3, sampen_r=0.1,
        sampen_distance="chebyshev", embedding_dimension=3, embedding_delay=4,
        target_recurrence_rate=0.05, epsilon_step=0.05, lmin=2, **kw)


def _check(value, lo, hi, label):
    if not (np.isfinite(value) and lo <= value <= hi):
        raise AssertionError(f"{label}: got {value}, expected within [{lo}, {hi}]")


# ----------------------------------------------------------------------
# Defect 1: recurrence threshold
# ----------------------------------------------------------------------

def test_d01_recurrence_threshold_is_a_quantile():
    """Perfect sinusoids of any rate have DET = 1 and are 'Highly regular' (2.1.1: DET 0.847 at 7.5 Hz)."""
    for rate in (4.0, 5.5, 6.25, 7.5, 8.0):
        r = _reg(*_sine(rate=rate))
        _check(r.determinism, 0.995, 1.0, f"DET of a perfect {rate} Hz sinusoid")
        assert r.regularity_label == "Highly regular / quasi-periodic", (rate, r.regularity_label)
    t, c, _ = _jittered(cv=0.05)
    r = _reg(t, c)
    _check(r.recurrence_rate, 0.0495, 0.0505, "achieved recurrence rate (target 0.05)")


# ----------------------------------------------------------------------
# Defect 2: line length independent of duration and of rate
# ----------------------------------------------------------------------

def test_d02_line_length_in_periods():
    """L of a perfect sinusoid is the 3-period cap for every duration and rate (2.1.1: 92 / 192 / 392 samples)."""
    for rate in (5.0, 5.5, 7.5):
        for dur in (2.0, 4.0, 8.0):
            r = _reg(*_sine(rate=rate, dur=dur))
            _check(r.line_length, 2.99, 3.01, f"L (periods), {rate} Hz, {dur} s")
    # An irregular vibrato: L does not grow with the number of cycles.
    short = np.mean([_reg(*_jittered(cv=0.05, ncyc=25, seed=s)[:2]).line_length for s in range(4)])
    long_ = np.mean([_reg(*_jittered(cv=0.05, ncyc=75, seed=s)[:2]).line_length for s in range(4)])
    _check(long_ / short, 0.75, 1.30, "L ratio, 75 versus 25 cycles of the same irregular vibrato")


# ----------------------------------------------------------------------
# Defect 3: slow pitch drift, and no index without vibrato
# ----------------------------------------------------------------------

def test_d03_drift_does_not_change_nonlinear_measures():
    """SampEn, DET, L and the label do not depend on pitch drift (2.1.1: SampEn 0.12 -> 0.63)."""
    t, c, _ = _jittered(cv=0.03, seed=1)
    base = _reg(t, c)
    for drift in (100.0, 400.0):
        r = _reg(t, c + drift * (t / t[-1] - 0.5))
        _check(r.sample_entropy - base.sample_entropy, -0.03, 0.03, f"SampEn change with {drift} c drift")
        _check(r.determinism - base.determinism, -0.01, 0.01, f"DET change with {drift} c drift")
        _check(r.line_length / base.line_length, 0.85, 1.15, f"L ratio with {drift} c drift")
        assert r.regularity_label == base.regularity_label
    t = np.arange(0.0, 4.0, 1.0 / TRACK_FS)
    r = _reg(t, np.linspace(-100.0, 100.0, t.size))
    assert r.num_cycles == 0 and np.isnan(r.regularity_index), "a glide without vibrato has an index"
    assert np.isnan(r.determinism) and np.isnan(r.sample_entropy) and np.isnan(r.line_length)
    assert r.regularity_label == "Insufficient data"


# ----------------------------------------------------------------------
# Defect 4: unvoiced gaps and region boundaries
# ----------------------------------------------------------------------

def test_d04_gaps_and_regions_are_not_bridged():
    """A perfect sinusoid stays perfect with a 0.2 s hole or as two regions (2.1.1: jitter 6.7 %, CV 9.3 %)."""
    t, c = _sine(dur=6.0)
    f0 = _hz(c)
    holed = f0.copy()
    holed[(t >= 3.0) & (t < 3.2)] = np.nan
    r = regularity.analyze_vibrato_regularity(t, holed, peak_prominence_cents=12.0, min_extent_cents=12.0)
    assert r.num_segments == 2
    _check(r.mean_rate_hz, 5.49, 5.51, "rate with an unvoiced gap")
    _check(r.jitter_local_percent, 0.0, 0.1, "jitter with an unvoiced gap")
    _check(r.cv_rate_percent, 0.0, 0.1, "CV of rate with an unvoiced gap")
    # Two regions given with their original time stamps (not closed up).
    keep = ((t >= 0.5) & (t <= 3.5)) | ((t >= 3.59) & (t <= 6.0))
    r = regularity.analyze_vibrato_regularity(t[keep], f0[keep], peak_prominence_cents=12.0,
                                              min_extent_cents=12.0)
    assert r.num_segments == 2
    _check(r.jitter_local_percent, 0.0, 0.1, "jitter over two regions")
    _check(r.shimmer_local_percent, 0.0, 0.1, "shimmer over two regions")
    _check(r.cv_rate_percent, 0.0, 0.1, "CV of rate over two regions")
    _check(r.determinism, 0.995, 1.0, "DET over two regions")


# ----------------------------------------------------------------------
# Defects 5 and 6: one timing definition, no mode switch
# ----------------------------------------------------------------------

def test_d05_duration_asymmetry_is_continuous():
    """Periodic skewed vibrato: asymmetry is measured at every size and jitter stays 0.

    2.1.1 reported -0.3 % for a true -7.5 %, and 2.8 % jitter at a true -16.7 %.
    """
    for a in (0.03, 0.06, 0.12, 0.15, 0.30):
        t, c, truth = _skewed(a)
        _, _, fc, _ = _pipeline(t, c)
        _check(fc["Shape_Duration_Asymmetry_percent"] - truth, -0.6, 0.6, f"duration asymmetry, a = {a}")
        _check(fc["FullCycle_Period_Jitter_SameAnchor_percent"], 0.0, 0.1, f"jitter, a = {a}")
        _check(fc["FullCycle_Rate_CV_percent"], 0.0, 0.1, f"CV of rate, a = {a}")
        _check(fc["FullCycle_Rate_Hz"], 5.499, 5.501, f"rate, a = {a}")


def test_d06_noise_does_not_switch_the_timing_model():
    """Symmetric sinusoid + 6-cent noise: one population of results (2.1.1: jitter 1.4 % or 6.9 %)."""
    jit, he, flag = [], [], []
    for seed in range(20):
        t, c = _sine(dur=6.0)
        c = c + 6.0 * np.random.default_rng(500 + seed).standard_normal(t.size)
        _, _, fc, idx = _pipeline(t, c)
        jit.append(fc["FullCycle_Period_Jitter_SameAnchor_percent"])
        he.append(fc["FullCycle_HalfExtent_cents"])
        flag.append(idx.cycle_model_info["preserve_shape"])
    assert not any(flag), "noise on a symmetric contour was described as asymmetry"
    _check(float(np.std(jit, ddof=1)), 0.0, 1.0, "trial-to-trial SD of jitter (2.1.1: 2.7)")
    _check(float(np.mean(he)), 49.5, 51.5, "half-extent under 6-cent noise (2.1.1: 52.8)")
    # Noise-induced jitter grows steadily with the noise level.
    means = []
    for sd in (1.0, 3.0, 6.0):
        v = []
        for seed in range(8):
            t, c = _sine(dur=6.0)
            c = c + sd * np.random.default_rng(seed).standard_normal(t.size)
            v.append(_pipeline(t, c)[2]["FullCycle_Period_Jitter_SameAnchor_percent"])
        means.append(float(np.mean(v)))
    assert means[0] < means[1] < means[2], means
    _check(means[2] / means[0], 4.0, 8.0, "jitter ratio for a 6-fold noise increase")


# ----------------------------------------------------------------------
# Defect 7: jitter not attenuated by the detection band-pass
# ----------------------------------------------------------------------

def test_d07_jitter_recovery_does_not_depend_on_rate():
    """Known 5 % period jitter is recovered alike at 5.5 and 7.5 Hz (2.1.1: 80 % and 50 %)."""
    rec = {}
    for rate in (5.5, 7.5):
        ratios = []
        for seed in range(8):
            t, c, T = _jittered(rate=rate, cv=0.05, seed=seed)
            _, _, fc, _ = _pipeline(t, c)
            ratios.append(fc["FullCycle_Period_Jitter_SameAnchor_percent"] / _true_same_anchor_jitter(T))
        rec[rate] = float(np.mean(ratios))
        _check(rec[rate], 0.85, 1.05, f"recovered fraction of the true jitter at {rate} Hz")
    _check(rec[7.5] / rec[5.5], 0.93, 1.07, "recovery at 7.5 Hz relative to 5.5 Hz")


# ----------------------------------------------------------------------
# Defect 8: no dependence on note duration
# ----------------------------------------------------------------------

def test_d08_perfect_sinusoid_has_no_duration_dependent_jitter():
    """Jitter and CV of a perfect sinusoid are below 0.1 % at 1.5 s and at 8 s (2.1.1: 0.82 % and 0.12 %)."""
    for dur in (1.5, 2.0, 8.0):
        _, _, fc, _ = _pipeline(*_sine(dur=dur))
        _check(fc["FullCycle_Period_Jitter_SameAnchor_percent"], 0.0, 0.1, f"jitter, {dur} s")
        _check(fc["FullCycle_Rate_CV_percent"], 0.0, 0.1, f"CV of rate, {dur} s")
        _check(fc["FullCycle_Rate_Hz"], 5.499, 5.501, f"rate, {dur} s")
        _check(fc["FullCycle_HalfExtent_cents"], 49.9, 50.1, f"half-extent, {dur} s")


# ----------------------------------------------------------------------
# Defect 9: perturbation of a periodic asymmetric vibrato
# ----------------------------------------------------------------------

def test_d09_periodic_asymmetric_vibrato_has_no_jitter():
    """Triangle with 30 % rise: complete-cycle jitter is 0 (doubled half-cycles gave 69 %)."""
    params, full, fc, _ = _pipeline(*_triangle(0.3))
    j = full_cycle_jitter_metrics(full)
    for key in ("jitter_local_percent", "jitter_rap_percent", "jitter_ppq5_percent", "jitter_ddp_percent"):
        _check(j[key], 0.0, 0.3, f"full-cycle {key}")
    _check(j["jitter_local_abs_ms"], 0.0, 0.5, "full-cycle absolute jitter (ms)")
    ct = np.array([p["cycle_time"] for p in params])
    he = np.array([p["half_extent_cents"] for p in params])
    st = np.array([p["extrema_time_1_s"] for p in params])
    g = core.analyze_vibrato(ct, he, start_times=st)
    _check(g["jitter"], 0.0, 0.005, "half-cycle same-direction jitter (fraction)")
    _check(g["jitter_percent"], 0.0, 0.5, "half-cycle same-direction jitter (%)")
    # What the doubled half-cycle series would have reported:
    assert core.compute_jitter_metrics(2.0 * ct)["jitter_local_percent"] > 50.0
    # Definitions on a known series of complete-cycle periods.
    T = np.array([10.0, 11.0, 9.0, 12.0, 8.0, 10.0, 11.0]) / 1000.0
    starts = np.concatenate([[0.0], np.cumsum(T)])
    wins = [{"anchor_kind": "peak", "period_s": T[i], "start_time_s": starts[i], "end_time_s": starts[i + 1]}
            for i in range(T.size)]
    ref = core.compute_jitter_metrics(T)
    got = full_cycle_jitter_metrics(wins)
    for key, value in ref.items():
        _check(got[key], value - 1e-9, value + 1e-9, f"full_cycle_jitter_metrics {key}")


# ----------------------------------------------------------------------
# Defect 10: one kind of standard deviation
# ----------------------------------------------------------------------

def test_d10_sd_and_cv_agree():
    """SD / mean equals the reported CV (2.1.1: 6.57 % against 7.35 % for five half-cycles)."""
    ct = np.array([0.090, 0.092, 0.088, 0.095, 0.085])
    he = np.array([50.0, 52.0, 47.0, 55.0, 46.0])
    g = core.analyze_vibrato(ct, he)
    cv_rate, cv_ext = core.compute_cv(ct, he)
    _check(100.0 * g["stdev_extent"] / g["mean_extent"], cv_ext - 1e-9, cv_ext + 1e-9, "extent SD / mean")
    _check(100.0 * g["stdev_rate"] / g["mean_rate"], cv_rate - 1e-9, cv_rate + 1e-9, "rate SD / mean")
    _check(g["stdev_extent"], np.std(he, ddof=1) - 1e-12, np.std(he, ddof=1) + 1e-12, "sample SD of extent")
    ref = 100.0 * np.std(ct, ddof=1) / np.mean(ct)
    _check(g["cv_cycle_time_percent"], ref - 1e-9, ref + 1e-9, "CV of half-cycle duration (%)")
    ref = np.mean(np.abs(ct[2:] - ct[:-2])) / np.mean(ct)
    _check(g["jitter"], ref - 1e-12, ref + 1e-12, "same-direction half-cycle jitter")
    one = core.analyze_vibrato(ct[:1], he[:1])
    assert np.isnan(one["stdev_rate"]) and np.isnan(one["jitter"]), "one half-cycle has no SD and no jitter"
    # The same half-cycles are used for both CVs.
    cv_rate, cv_ext = core.compute_cv([0.09, 0.09, 0.09, 0.2, 0.2, 0.2], [50, 51, 49, np.nan, np.nan, np.nan])
    _check(cv_rate, 0.0, 1e-9, "CV of rate over the half-cycles that have an extent")


# ----------------------------------------------------------------------
# Defect 11: neighbours only, within regions
# ----------------------------------------------------------------------

def _regular_roi(rate, he, t0, n=10):
    period = 1.0 / rate
    hc = []
    for i in range(2 * n):
        k1, k2 = ("peak", "trough") if i % 2 == 0 else ("trough", "peak")
        hc.append({"t1": t0 + i * period / 2, "t2": t0 + (i + 1) * period / 2,
                   "v1": he if k1 == "peak" else -he, "v2": -he if k1 == "peak" else he,
                   "kind1": k1, "kind2": k2, "half_extent_cents": he})
    tt = np.arange(t0 - 0.1, t0 + n * period + 0.1, 0.01)
    full = full_cycle_measurements(hc, tt, he * np.cos(2 * np.pi * rate * (tt - t0)))
    for c in full:
        c["Region_Start"], c["Region_End"] = t0, t0 + n * period
    return full


def test_d11_pooled_regions_and_holes():
    """Two regular regions pooled: jitter, shimmer and CV stay 0 (2.1.1: 1.0 %, 1.0 %, 9.2 %)."""
    pooled = _regular_roi(5.0, 50.0, 0.0) + _regular_roi(6.0, 60.0, 10.0)
    s = summarize_full_cycles(pooled)
    for key in ("FullCycle_Period_Jitter_SameAnchor_percent", "FullCycle_Extent_Shimmer_SameAnchor_percent",
                "FullCycle_Rate_CV_percent", "FullCycle_HalfExtent_CV_percent", "FullCycle_Rate_SD_Hz"):
        _check(s[key], 0.0, 1e-6, f"pooled regions {key}")
    _check(s["FullCycle_Rate_Hz"], 5.49, 5.51, "pooled mean rate")
    # A slow period glide with 8 cycles removed: only neighbours are differenced.
    T = np.linspace(0.16, 0.22, 30)
    starts = np.concatenate([[0.0], np.cumsum(T)])
    keep = list(range(11)) + list(range(19, 30))
    wins = [{"anchor_kind": "peak", "period_s": T[i], "full_extent_cents": 100.0,
             "start_time_s": starts[i], "end_time_s": starts[i + 1]} for i in keep]
    d = np.concatenate([np.abs(np.diff(T[:11])), np.abs(np.diff(T[19:]))])
    ref = 100.0 * np.mean(d) / np.mean(T[keep])
    got = summarize_full_cycles(wins)["FullCycle_Period_Jitter_SameAnchor_percent"]
    _check(got, ref - 1e-9, ref + 1e-9, "jitter with a hole in the cycle sequence")
    # The gap rule also sees a hole in the time axis (frames dropped by the caller).
    tu = np.arange(0.0, 3.0, 1.0 / FS)
    cu = 50.0 * np.cos(2.0 * np.pi * 5.5 * tu)
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4, median_kernel_size=0)
    keep = ~((tu >= 1.475) & (tu < 1.525))
    out = core.detect_vibrato_cycles(tu[keep], cu[keep], filt[keep])
    times, ext = out[-1].refined_times, out[3]
    crossing = [i for i in range(len(times) - 1) if times[i] < 1.475 and times[i + 1] > 1.525]
    assert crossing and all(not np.isfinite(ext[i]) for i in crossing), "half-cycle across a time-axis hole kept"


# ----------------------------------------------------------------------
# Other corrected observations
# ----------------------------------------------------------------------

def test_index_and_label():
    """The index is NaN when an input is missing; the label uses the cycle measures."""
    f = regularity.compute_preliminary_regularity_index
    _check(f(1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0), 100.0, 100.0, "index of a strictly periodic vibrato")
    assert np.isnan(f(1.0, 4.0, 0.0, np.nan, np.nan, np.nan, np.nan)), "missing cycle measures scored (2.1.1: 75)"
    assert np.isnan(f(1.0, 4.0, np.nan, 0.0, 0.0, 0.0, 0.0)), "missing SampEn scored (2.1.1: 80)"
    assert np.isnan(f(np.nan, 4.0, 0.1, 0.0, 0.0, 0.0, 0.0))
    _check(f(1.0, 4.0, np.inf, 0.0, 0.0, 0.0, 0.0), 80.0 - 1e-9, 80.0 + 1e-9, "infinite SampEn is a result")
    _check(_reg(*_sine()).regularity_index, 99.9, 100.0, "index of a perfect sinusoid (2.1.1: 98.8)")
    labels = [_reg(*_jittered(cv=0.10, seed=s)[:2]).regularity_label for s in range(4)]
    assert "Highly regular / quasi-periodic" not in labels, f"10 % rate jitter labelled highly regular: {labels}"
    assert regularity.classify_regularity(0.99, 2.0, 0.1, 20, jitter_local=9.0) != "Highly regular / quasi-periodic"
    assert regularity.classify_regularity(0.99, 2.0, 0.1, 20, cv_rate=1.0, cv_extent=2.0, jitter_local=1.0,
                                          shimmer_local=2.0) == "Highly regular / quasi-periodic"
    # The index falls as irregularity is added in steps.
    idx = [float(np.mean([_reg(*_jittered(cv=cv, seed=s)[:2]).regularity_index for s in range(3)]))
           for cv in (0.0, 0.02, 0.05, 0.10, 0.20)]
    assert all(a > b for a, b in zip(idx[:-1], idx[1:])), idx


def test_nonlinear_measures_do_not_depend_on_sampling_rate():
    """SampEn, DET and L are the same for a contour sampled at 50, 100 or 200 Hz."""
    t, c, _ = _jittered(cv=0.10, seed=0)
    res = [_reg(t, c, resample_fs=fs) for fs in (50.0, 100.0, 200.0)]
    se = [r.sample_entropy for r in res]
    _check(max(se) - min(se), 0.0, 0.03, "SampEn spread over 50 / 100 / 200 Hz")
    det = [r.determinism for r in res]
    _check(max(det) - min(det), 0.0, 0.01, "DET spread over 50 / 100 / 200 Hz")
    L = [r.line_length for r in res]
    _check(max(L) / min(L), 1.0, 1.05, "L ratio over 50 / 100 / 200 Hz")
    for fs in (50.0, 100.0, 200.0):
        r = _reg(*_sine(dur=6.0), resample_fs=fs)
        _check(r.sample_entropy, 0.0, 0.005, f"SampEn of a perfect sinusoid at {fs} Hz")
        _check(r.line_length, 2.99, 3.01, f"L of a perfect sinusoid at {fs} Hz")
    # Same vibrato at another rate: same values.
    a = _reg(*_jittered(rate=4.5, cv=0.05, seed=3)[:2])
    b = _reg(*_jittered(rate=7.0, cv=0.05, seed=3)[:2])
    _check(a.sample_entropy - b.sample_entropy, -0.04, 0.04, "SampEn, 4.5 versus 7.0 Hz, same relative jitter")


def test_cycle_mean_absolute_deviation():
    """Mean absolute deviation of a sinusoid cycle is 2 A / pi (2.1.1: 1 % low)."""
    _, _, fc, _ = _pipeline(*_sine())
    _check(fc["Shape_Cycle_MAD_cents"], 31.83 - 0.05, 31.83 + 0.05, "cycle mean absolute deviation")
    assert fc["Shape_Cycle_MeanAbsDeviation_cents"] == fc["Shape_Cycle_MAD_cents"]
    _check(fc["Shape_Contour_Skewness"], -0.001, 0.001, "skewness of a sinusoid cycle")


def test_noise_floor_pooling_and_cutoff():
    """Regions pool as RMS; a fifth vibrato harmonic at a 100 Hz frame rate is not noise."""
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 8.0, 1.0 / 200.0)
    noise = np.where(t < 4.0, 1.0, 5.0) * rng.standard_normal(t.size)
    r = noise_floor_for_regions(t, _hz(50 * np.cos(2 * np.pi * 5.5 * t) + noise), [(0.0, 3.99), (4.0, 8.0)], 50.0)
    _check(r["F0NoiseFloor_SD_cents"], 3.3, 3.9, "pooled SD of regions with SD 1 and 5 (RMS 3.61)")
    t = np.arange(0.0, 4.0, 0.01)
    c = 50 * (np.cos(2 * np.pi * 5.5 * t) + 0.05 * np.cos(2 * np.pi * 27.5 * t))
    _check(tracker_noise_floor(c, 100.0)["sigma_cents"], 0.0, 0.3, "noise-free contour with a fifth harmonic")
    est = [tracker_noise_floor(50 * np.cos(2 * np.pi * 5.5 * t) + 2.0 * np.random.default_rng(s).standard_normal(t.size),
                               100.0)["sigma_cents"] for s in range(20)]
    _check(float(np.mean(est)), 1.85, 2.15, "white noise SD 2 at a 100 Hz frame rate")


def test_outlier_filter_keeps_a_second_note():
    """With frame times, a sustained second note is kept and a sustained octave error is removed."""
    t = np.arange(0.0, 6.0, 0.005)
    vib = 50.0 * np.cos(2.0 * np.pi * 5.5 * t)
    two_notes = _hz(vib + np.where(t < 4.0, 0.0, 400.0))
    out = filters.filter_pitch_outliers(two_notes, threshold=5.0, times=t)
    _check(float(np.mean(~np.isfinite(out))), 0.0, 0.0, "fraction removed, second note 400 cents higher")
    octave = _hz(vib) * np.where((t > 2.0) & (t < 3.0), 2.0, 1.0)
    out = filters.filter_pitch_outliers(octave, threshold=5.0, times=t)
    _check(float(np.mean(~np.isfinite(out))), 0.16, 0.17, "fraction removed, 1 s octave error")
    spike = _hz(vib)
    spike[400:404] *= 1.5
    out = filters.filter_pitch_outliers(spike, threshold=5.0, times=t)
    assert np.all(~np.isfinite(out[400:404])) and np.isfinite(out[399]) and np.isfinite(out[404])
    kept = core.filter_vibrato_cycles([{"half_extent_cents": 50.0, "vibrato_rate_hz": np.nan}])
    assert kept == [], "a half-cycle without a rate was kept"


# ----------------------------------------------------------------------
# Second round (end-to-end grid of synthetic voices)
# ----------------------------------------------------------------------

def _shaped(dur=4.0, rate=5.5, ext=50.0, h2=0.0, onset_s=0.0, gaps=()):
    """ext [sin p + h2 cos 2p], optionally starting after a straight stretch or interrupted.

    The vibrato sets in over 0.3 s after ``onset_s``; each (start, end) in
    ``gaps`` removes the vibrato with 80 ms raised-cosine ramps. With
    h2 = 0.4 every crest has two equal maxima and the trough is deep and
    narrow; true half-extent = ext (1.4 + 0.7125) / 2.
    """
    t = np.arange(0.0, dur, 1.0 / TRACK_FS)
    p = 2.0 * np.pi * rate * t
    x = ext * (np.sin(p) + h2 * np.cos(2.0 * p))
    if onset_s > 0:
        x = x * np.clip((t - onset_s) / 0.3, 0.0, 1.0)
    for g0, g1 in gaps:
        w = np.where((t >= g0) & (t <= g1), 0.0, 1.0)
        k = int(0.08 * TRACK_FS)
        ker = np.hanning(2 * k + 1)
        x = x * np.convolve(w, ker / ker.sum(), mode="same")
    return t, x


def test_r2_nonlinear_measures_are_graded():
    """No cliff: a negligible deviation costs nothing, and the index falls step by step.

    Before: L fell from the cap to 0.7 and the index by 6 to 8 points for a
    tracker noise of 0.16 cents or a fixed 20 % second harmonic.
    """
    perfect = _reg(*_sine())
    _check(perfect.regularity_index, 99.9, 100.0, "index, perfect sinusoid")
    for h2 in (0.1, 0.2, 0.4):
        r = _reg(*_shaped(h2=h2))
        _check(r.regularity_index, 99.8, 100.0, f"index, periodic contour with {h2} second harmonic")
        _check(r.sample_entropy, 0.0, 0.005, f"SampEn, periodic contour with {h2} second harmonic")
        _check(r.line_length, 2.99, 3.01, f"L, periodic contour with {h2} second harmonic")
    means = []
    for sd in (0.2, 1.0, 2.0, 5.0, 10.0, 20.0):
        v = []
        for seed in range(4):
            t, c = _sine()
            v.append(_reg(t, c + sd * np.random.default_rng(1000 + seed).standard_normal(t.size)).regularity_index)
        means.append(float(np.mean(v)))
    _check(means[0], 99.5, 100.0, "index with 0.2-cent frame noise (0.4 % of the half-extent)")
    _check(means[1], 98.5, 100.0, "index with 1-cent frame noise")
    _check(means[2], 96.0, 99.5, "index with 2-cent frame noise (2.1.1 definitions: about 87)")
    _check(means[3], 85.0, 96.0, "index with 5-cent frame noise")
    _check(means[4], 55.0, 80.0, "index with 10-cent frame noise")
    _check(means[5], 30.0, 60.0, "index with 20-cent frame noise")
    assert all(a > b for a, b in zip(means[:-1], means[1:])), means
    # A period estimate that is off by one bad first cycle must not matter.
    t, c = _sine()
    c[:int(0.25 * TRACK_FS)] *= np.linspace(0.6, 1.0, int(0.25 * TRACK_FS))
    _check(_reg(t, c).regularity_index, 99.0, 100.0, "index with a distorted first cycle")


def test_r2_nonlinear_measures_only_where_vibrato_is():
    """A straight stretch before the vibrato does not decide the value (before: 82.9 against 99.2)."""
    a = _reg(*_shaped(onset_s=1.0))
    b = _reg(*_shaped(onset_s=2.0))
    _check(a.regularity_index, 99.5, 100.0, "index, vibrato after 1 s of straight tone")
    _check(b.regularity_index, 99.5, 100.0, "index, vibrato after 2 s of straight tone")
    _check(a.line_length - b.line_length, -0.05, 0.05, "L, 1 s against 2 s of straight tone")
    assert a.regularity_label == b.regularity_label == "Highly regular / quasi-periodic"
    _check(a.mean_rate_hz, 5.49, 5.51, "rate of the regularity layer after a vibrato onset")


def test_r2_cycle_with_two_maxima():
    """Crest with two equal maxima: the regularity layer and the primary model agree (before: 25.8 % against 0.4 %)."""
    t, c = _shaped(h2=0.4)
    r = _reg(t, c)
    _, _, fc, _ = _pipeline(t, c)
    _check(r.jitter_local_percent, 0.0, 0.3, "regularity-layer jitter, periodic two-maximum cycle")
    _check(fc["FullCycle_Period_Jitter_SameAnchor_percent"], 0.0, 0.3, "primary jitter, same contour")
    _check(r.mean_rate_hz - fc["FullCycle_Rate_Hz"], -0.005, 0.005, "rate, regularity layer minus primary")
    _check(r.mean_extent_cents - fc["FullCycle_HalfExtent_cents"], -0.3, 0.3, "half-extent, layer minus primary")
    _check(r.shimmer_local_percent, 0.0, 0.5, "regularity-layer shimmer, periodic two-maximum cycle")
    assert r.regularity_label == "Highly regular / quasi-periodic", r.regularity_label
    # Irregular contours: the two cycle definitions give the same jitter within a tenth.
    for seed in range(3):
        t, c, _ = _jittered(cv=0.05, seed=seed)
        r = _reg(t, c)
        _, full, _, _ = _pipeline(t, c)
        peak = [w for w in full if w["anchor_kind"] == "peak"]
        ref = summarize_full_cycles(peak)["FullCycle_Period_Jitter_SameAnchor_percent"]
        _check(r.jitter_local_percent / ref, 0.9, 1.1, "jitter, regularity layer / primary peak-anchored cycles")


def test_r2_interrupted_vibrato():
    """Cycles on the fade into and out of an interruption are not measured.

    Before: 5.55 Hz and CV 3.7 % (one interruption), 5.70 Hz and CV 7.1 %
    (two), for a true 5.50 Hz without jitter.
    """
    cases = {"one interruption": ((1.5, 2.1),), "two interruptions": ((1.0, 1.5), (2.5, 3.0))}
    for label, gaps in cases.items():
        t, c = _shaped(gaps=gaps)
        _, full, fc, _ = _pipeline(t, c)
        _check(fc["FullCycle_Rate_Hz"], 5.495, 5.505, f"rate, {label}")
        _check(fc["FullCycle_Rate_CV_percent"], 0.0, 0.3, f"CV of rate, {label}")
        _check(fc["FullCycle_HalfExtent_cents"], 49.5, 50.5, f"half-extent, {label}")
        for g0, g1 in gaps:
            assert not any(w["start_time_s"] < g1 and w["end_time_s"] > g0 for w in full), "window spans an interruption"
    # The same contour with the 2.1.x rule (voiced-segment boundaries only):
    t, c = _shaped(gaps=cases["two interruptions"])
    tu, cu = utils.resample_to_uniform_time(t, c, new_sr=int(FS), method="linear")
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4, median_kernel_size=0)
    _, _, _, ext, tv, rv, idx = core.detect_vibrato_cycles(tu, cu, filt, prominence=5.0, distance=5, smoothing_window=3)
    params = core.filter_vibrato_cycles(core.compute_cycle_parameters(tv, rv, ext, idx), 10.0, 300.0, 2.0, 15.0)
    old, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0, vibrato_gap_periods=None)
    old_rate = summarize_full_cycles(full_cycle_measurements(half_cycles_from_params(old), tu, cu))["FullCycle_Rate_Hz"]
    assert old_rate > 5.6, f"the test contour does not reproduce the bias ({old_rate})"
    # Vibrato that sets in after a straight stretch: the cycles of the onset ramp are not measured either.
    _, _, fc, _ = _pipeline(*_shaped(onset_s=1.0))
    _check(fc["FullCycle_Rate_Hz"], 5.495, 5.505, "rate after a vibrato onset (before: 5.52)")
    # A steady vibrato is not touched by the new rule.
    t, c = _sine()
    tu, cu = utils.resample_to_uniform_time(t, c, new_sr=int(FS), method="linear")
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4, median_kernel_size=0)
    _, _, _, ext, tv, rv, idx = core.detect_vibrato_cycles(tu, cu, filt, prominence=5.0, distance=5, smoothing_window=3)
    params = core.filter_vibrato_cycles(core.compute_cycle_parameters(tv, rv, ext, idx), 10.0, 300.0, 2.0, 15.0)
    new, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0)
    old, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0, vibrato_gap_periods=None)
    assert len(new) == len(old), "the run guard removed half-cycles of a steady vibrato"


def test_r2_outlier_filter_keeps_cycle_extremes():
    """Deep narrow troughs of every cycle are contour, not outliers (before: cut, half-extent 45 for a true 52.8)."""
    t, c = _shaped(h2=0.4)
    f0 = _hz(c)
    out = filters.filter_pitch_outliers(f0, threshold=5.0)
    removed_by_window = float(np.mean(np.abs(f0 - np.median(f0)) > 5.0 * np.median(np.abs(f0 - np.median(f0)))))
    assert removed_by_window > 0.02, "test setup: the global window does not reach the troughs"
    _check(float(np.mean(~np.isfinite(out))), 0.0, 0.0, "fraction of frames removed from a periodic contour")
    _, _, fc, _ = _pipeline(t, 1200.0 * np.log2(out / 220.0))
    true_he = 50.0 * (1.4 + 0.7125) / 2.0
    _check(fc["FullCycle_HalfExtent_cents"], true_he - 0.6, true_he + 0.6, "half-extent with deep troughs")
    # A real glitch is still removed.
    bad = f0.copy()
    bad[300:303] *= 1.3
    out = filters.filter_pitch_outliers(bad, threshold=5.0)
    assert np.all(~np.isfinite(out[300:303])) and np.isfinite(out[299]) and np.isfinite(out[303])
    # Octave errors: single frames and runs of 3 to 10 frames, up and down,
    # on the symmetric and on the deep-trough contour, with and without times.
    for contour in (_hz(_sine()[1]), f0):
        for use_times in (False, True):
            injected = contour.copy()
            mask = np.zeros(injected.size, dtype=bool)
            for start, length, factor in ((60, 1, 2.0), (131, 1, 0.5), (205, 3, 2.0), (290, 5, 0.5),
                                          (377, 7, 2.0), (466, 10, 0.5), (560, 10, 2.0), (655, 4, 0.5)):
                injected[start:start + length] *= factor
                mask[start:start + length] = True
            out = filters.filter_pitch_outliers(injected, threshold=5.0, times=t if use_times else None)
            removed = ~np.isfinite(out)
            assert np.all(removed[mask]), "an injected octave error was kept"
            assert not np.any(removed[~mask]), "frames of the contour were removed with the octave errors"


def test_rate_from_mean_period():
    """FullCycle_Rate_FromMeanPeriod_Hz is the reciprocal of the mean period."""
    from cycle_model import summarize_full_cycles
    periods = [0.15, 0.20, 0.25, 0.20]
    full = [{"period_s": p, "rate_hz": 1.0 / p, "half_extent_cents": 50.0, "full_extent_cents": 100.0} for p in periods]
    out = summarize_full_cycles(full)
    assert abs(out["FullCycle_Rate_FromMeanPeriod_Hz"] - 5.0) < 1e-9, out["FullCycle_Rate_FromMeanPeriod_Hz"]
    assert out["FullCycle_Rate_Hz"] > 5.0, out["FullCycle_Rate_Hz"]


def main():
    tests = [
        test_rate_from_mean_period,
        test_d01_recurrence_threshold_is_a_quantile,
        test_d02_line_length_in_periods,
        test_d03_drift_does_not_change_nonlinear_measures,
        test_d04_gaps_and_regions_are_not_bridged,
        test_d05_duration_asymmetry_is_continuous,
        test_d06_noise_does_not_switch_the_timing_model,
        test_d07_jitter_recovery_does_not_depend_on_rate,
        test_d08_perfect_sinusoid_has_no_duration_dependent_jitter,
        test_d09_periodic_asymmetric_vibrato_has_no_jitter,
        test_d10_sd_and_cv_agree,
        test_d11_pooled_regions_and_holes,
        test_index_and_label,
        test_nonlinear_measures_do_not_depend_on_sampling_rate,
        test_cycle_mean_absolute_deviation,
        test_noise_floor_pooling_and_cutoff,
        test_outlier_filter_keeps_a_second_note,
        test_r2_nonlinear_measures_are_graded,
        test_r2_nonlinear_measures_only_where_vibrato_is,
        test_r2_cycle_with_two_maxima,
        test_r2_interrupted_vibrato,
        test_r2_outlier_filter_keeps_cycle_extremes,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL: {test.__name__}: {exc}")
    if failed:
        print(f"{failed} of {len(tests)} checks failed.")
        sys.exit(1)
    print(f"All {len(tests)} cycle and regularity audit checks passed.")


if __name__ == "__main__":
    main()
