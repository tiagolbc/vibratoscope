"""Regression checks for the VibratoScope 2.2.0 corrections to the
source-filter AM/FM module and to the Research Profile.

Each check reproduces one defect of the 2.2.0 audit with a synthetic signal
of known truth and asserts the corrected value. Run from the package root:
    python tests/audit_2_2_amfm_profile.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import vibrato_source_filter_amfm as sfm  # noqa: E402
import research_profile as rp  # noqa: E402

SR = 44100
FV = 5.5
EXT = 50.0


def _check(value, lo, hi, name):
    assert np.isfinite(value) and lo <= value <= hi, f"{name}: {value} not in [{lo}, {hi}]"


# ----------------------------------------------------------------------------
# Synthesis
# ----------------------------------------------------------------------------
def _tone(f0b=220.0, dur=3.0, tilt="flat", am=0.0, am_mult=1.0, am_lag_deg=0.0,
          resonator=None, crescendo_db=0.0, lead_silence=0.0, nharm=20):
    """Harmonic complex, FM 5.5 Hz +-50 cents (FM = sin), optional
    AM = 1 + am * sin(2 pi FV am_mult t - lag), optional two-pole resonator
    (fc, bandwidth). Returns audio, F0 frame times (5 ms, from 0), F0, AM envelope."""
    t = np.arange(int(round(dur * SR))) / SR
    f0 = f0b * 2.0 ** (EXT * np.sin(2 * np.pi * FV * t) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(t.size)
    for h in range(1, nharm + 1):
        if h * f0b * 1.03 >= 0.45 * SR:
            break
        y += (1.0 if tilt == "flat" else 1.0 / h) * np.sin(h * ph)
    if resonator is not None:
        fc, bw = resonator
        r = np.exp(-np.pi * bw / SR)
        y = lfilter([1.0], [1.0, -2 * r * np.cos(2 * np.pi * fc / SR), r * r], y)
    env = 1.0 + am * np.sin(2 * np.pi * FV * am_mult * t - np.deg2rad(am_lag_deg))
    y = y * env
    if crescendo_db:
        y = y * 10 ** (crescendo_db * (t / dur - 0.5) / 20.0)
    y = 0.5 * y / np.max(np.abs(y))
    if lead_silence > 0:
        y = np.concatenate([np.zeros(int(round(lead_silence * SR))), y])
    tf = np.arange(0.0, dur + 1e-9, 0.005)
    f0f = f0b * 2.0 ** (EXT * np.sin(2 * np.pi * FV * tf) / 1200.0)
    return y, tf, f0f, (t, env)


def _run(y, tf, f0f, **kw):
    fm = 1200.0 * np.log2(f0f / np.median(f0f))
    options = kw.pop("options", None)
    return sfm.analyze_source_filter_amfm(y, SR, tf, f0f, fm, options=options, **kw)


def _resonator_db(freq, fc, bw):
    r = np.exp(-np.pi * bw / SR)
    z = np.exp(1j * 2 * np.pi * np.asarray(freq) / SR)
    return 20 * np.log10(np.abs(1.0 / (1 - 2 * r * np.cos(2 * np.pi * fc / SR) / z + r * r / z ** 2)))


def _truth_sd(res, t, env):
    """SD of the true AM (dB) at the frame times, band-passed and trimmed like the module."""
    fs = 1.0 / np.median(np.diff(res.times_s))
    truth = sfm._bandpass(20 * np.log10(np.interp(res.times_s, t, env)), fs, 2.0, 15.0, 4)
    return float(np.std(truth[res.keep_mask], ddof=1))


# ----------------------------------------------------------------------------
# Source-filter AM/FM
# ----------------------------------------------------------------------------
def test_d01_time_offset_between_f0_and_audio():
    """F0 times re-zeroed at voicing onset, audio with 0.25 s of leading silence."""
    y, tf, f0f, _ = _tone(am=0.2, lead_silence=0.25)
    r = _run(y, tf, f0f, time_offset_s=0.25)
    _check(r.observed_fm_am_r, 0.98, 1.0, "r with time offset")
    _check(abs(r.observed_fm_am_lag_s), 0.0, 0.002, "lag with time offset")
    _check(r.observed_am_sd_db, 1.17, 1.30, "AM SD with time offset")
    r_opt = _run(y, tf, f0f, options={"f0_time_offset_s": 0.25})
    assert abs(r_opt.observed_fm_am_r - r.observed_fm_am_r) < 1e-9
    # Without the offset the same signal gives a wrong coupling (the defect).
    r0 = _run(y, tf, f0f)
    assert r0.observed_fm_am_r < 0.6
    # Audio shorter than the F0 contour is reported in the notes.
    r1 = _run(y[: int(1.5 * SR)], tf, f0f, time_offset_s=0.25)
    assert any("time offset" in n for n in r1.notes), r1.notes


def test_d02_fm_alone_is_not_am():
    """Flat spectrum, FM only: truth is 0 dB of AM on every harmonic."""
    for f0b, old_min in ((220.0, 0.15), (440.0, 0.5)):
        y, tf, f0f, _ = _tone(f0b)
        r = _run(y, tf, f0f)
        _check(r.observed_am_sd_db, 0.0, 0.02, f"observed AM SD, FM only, {f0b} Hz")
        _check(r.harmonic_level_rms_sd_db, 0.0, 0.03, f"harmonic level SD, FM only, {f0b} Hz")
        assert r.interpretation_label == "low_am_or_undetermined", r.interpretation_label
        assert r.coupling_order_label == "none_detected", r.coupling_order_label
        old = _run(y, tf, f0f, options={"tracking_method": "stft_peak"})
        assert old.observed_am_sd_db > old_min, "the 2.1.x tracker no longer shows the defect"


def test_d03_am_at_twice_the_vibrato_rate():
    y, tf, f0f, _ = _tone(am=0.2, am_mult=2.0)
    r = _run(y, tf, f0f)
    assert r.coupling_order_label == "2x_vibrato_rate", r.coupling_order_label
    assert r.coupling_significant is True
    _check(r.observed_am_2x_variance_fraction, 0.9, 1.0, "2x variance share")
    _check(r.observed_am_1x_variance_fraction, 0.0, 0.05, "1x variance share")
    _check(r.observed_fm_am_plv_2x, 0.95, 1.0, "PLV at 2x")
    _check(r.observed_am_dominant_rate_hz, 10.5, 11.5, "dominant AM rate")
    y, tf, f0f, _ = _tone(am=0.2)
    r = _run(y, tf, f0f)
    assert r.coupling_order_label == "1x_vibrato_rate" and r.coupling_significant is True
    _check(abs(r.observed_fm_am_phase_lag_deg), 0.0, 3.0, "phase lag, in-phase AM")
    # a resonance centred on H3: the predicted AM of that harmonic is at 2x
    y, tf, f0f, _ = _tone(resonator=(660.0, 80.0))
    r = _run(y, tf, f0f)
    assert r.harmonic_dominant_order[2] == 2.0, r.harmonic_dominant_order


def test_d04_source_tilt_is_not_filter_am():
    for f0b in (220.0, 440.0):
        y, tf, f0f, _ = _tone(f0b, tilt="1/h")
        r = _run(y, tf, f0f)
        _check(r.predicted_am_sd_db, 0.0, 0.02, f"predicted AM SD, tilted source without filter, {f0b} Hz")


def test_d05_d10_prediction_near_a_resonance_and_top_harmonic():
    fc, bw = 700.0, 80.0
    y, tf, f0f, _ = _tone(resonator=(fc, bw))
    r = _run(y, tf, f0f)
    k = r.keep_mask
    f0_frames = 220.0 * 2.0 ** (EXT * np.sin(2 * np.pi * FV * r.times_s) / 1200.0)
    for h, lo, hi in ((2, 0.85, 1.15), (3, 0.90, 1.10), (4, 0.90, 1.10)):
        truth = _resonator_db(h * f0_frames, fc, bw)
        truth_sd = float(np.std(truth[k]))
        pred_sd = float(np.nanstd(r.harmonic_predicted_db[k, h - 1]))
        _check(pred_sd / truth_sd, lo, hi, f"predicted / true AM SD of H{h}")
    tracked = np.where(np.any(np.isfinite(r.harmonic_amps_db), axis=0))[0]
    assert tracked.size == 12
    assert np.all(np.any(np.isfinite(r.harmonic_predicted_db[:, tracked]), axis=0)), "a tracked harmonic has no prediction"


def test_d06_explained_variance_fraction():
    y, tf, f0f, _ = _tone(resonator=(700.0, 80.0))
    r = _run(y, tf, f0f)
    _check(r.predicted_fraction_of_observed_variance, 0.95, 1.0, "explained variance, resonator only")
    _check(r.harmonic_level_explained_fraction, 0.90, 1.0, "pooled explained variance, resonator only")
    obs, res = r.observed_am_component_db[r.keep_mask], r.residual_am_component_db[r.keep_mask]
    direct = 1.0 - np.var(res, ddof=1) / np.var(obs, ddof=1)
    assert abs(direct - r.predicted_fraction_of_observed_variance) < 1e-9
    for lag in (0.0, 90.0):
        y, tf, f0f, _ = _tone(am=0.2, am_lag_deg=lag)
        r = _run(y, tf, f0f)
        _check(r.predicted_fraction_of_observed_variance, 0.0, 0.02, f"explained variance, common AM lag {lag}")


def test_d07_label_filter_only_and_crescendo():
    for f0b, fc in ((220.0, 700.0), (220.0, 660.0), (440.0, 950.0), (440.0, 880.0), (220.0, 1210.0)):
        y, tf, f0f, _ = _tone(f0b, resonator=(fc, 80.0))
        r = _run(y, tf, f0f)
        assert r.interpretation_label == "mostly_filter_predicted_am", (f0b, fc, r.interpretation_label)
    for am, lag in ((0.2, 0.0), (0.2, 90.0)):
        y, tf, f0f, _ = _tone(am=am, am_lag_deg=lag)
        r = _run(y, tf, f0f)
        assert r.interpretation_label == "mostly_residual_or_unexplained_am", r.interpretation_label
    base = None
    for cres in (0.0, 6.0, 12.0):
        y, tf, f0f, _ = _tone(resonator=(700.0, 80.0), crescendo_db=cres)
        r = _run(y, tf, f0f)
        cur = (r.interpretation_label, r.common_mode_am_sd_db, r.harmonic_specific_fraction)
        if base is None:
            base = cur
        assert cur[0] == base[0], (cres, cur[0])
        _check(cur[1] / base[1], 0.98, 1.02, f"common-mode SD ratio with {cres} dB crescendo")
        _check(cur[2] / base[2], 0.98, 1.02, f"harmonic-specific fraction ratio with {cres} dB crescendo")


def test_d08_scatter_r_is_observed_vs_predicted():
    y, tf, f0f, _ = _tone(resonator=(1210.0, 80.0))
    r = _run(y, tf, f0f)
    k = r.keep_mask
    direct = np.corrcoef(r.observed_am_component_db[k], r.predicted_filter_am_component_db[k])[0, 1]
    assert abs(direct - r.observed_predicted_r) < 1e-9
    assert abs(sfm.source_filter_amfm_result_to_dict(r)["SFAMFM_ObservedPredicted_r"] - direct) < 1e-9


def test_d09_significance_and_reliability():
    rng = np.random.default_rng(1)
    fs = 200.0
    for dur in (1.0, 3.0):
        n = int(dur * fs)
        fm = 50 * np.sin(2 * np.pi * FV * np.arange(n) / fs)
        cycles = dur * FV
        false_plv = false_r = 0
        for _ in range(300):
            am = sfm._bandpass(rng.standard_normal(n), fs, 2.0, 15.0, 4)
            false_plv += sfm._plv_p_value(sfm._phase_locking_value(fm, am), cycles) < 0.05
            false_r += sfm._r_p_value(sfm._safe_corr(fm, am), cycles) < 0.05
        assert false_plv <= 15 and false_r <= 15, (dur, false_plv, false_r)  # <= 5 %
    y, tf, f0f, _ = _tone(am=0.2)
    r = _run(y, tf, f0f)
    assert r.reliability_label == "experimental_good"
    _check(r.n_vibrato_cycles, 13.0, 16.5, "vibrato cycles, 3 s")
    assert r.observed_fm_am_plv_p < 0.001 and r.observed_fm_am_r_p < 0.001
    y, tf, f0f, _ = _tone(am=0.2, dur=0.4)
    r = _run(y, tf, f0f)
    assert r.reliability_label == "low", r.reliability_label
    y, tf, f0f, _ = _tone(am=0.2, dur=1.0)
    r = _run(y, tf, f0f)
    assert r.reliability_label == "moderate", r.reliability_label


def test_edges_trimmed_and_lag_below_frame_step():
    """Values found correct in the audit stay correct: depth, lag, sign, wrap."""
    for lag_deg in (0.0, 10.0, 45.0, 90.0, -90.0, 150.0):
        y, tf, f0f, (t, env) = _tone(am=0.2, am_lag_deg=lag_deg)
        r = _run(y, tf, f0f)
        true_lag = lag_deg / 360.0 / FV
        _check(abs(r.observed_fm_am_lag_s - true_lag), 0.0, 0.001, f"lag error at {lag_deg} deg")
        _check(abs(r.observed_fm_am_phase_lag_deg - lag_deg), 0.0, 3.0, f"phase lag at {lag_deg} deg")
        _check(r.observed_am_sd_db / _truth_sd(r, t, env), 0.97, 1.03, f"AM SD / truth at {lag_deg} deg")
        _check(r.observed_fm_am_plv, 0.97, 1.0, f"PLV at {lag_deg} deg")
        _check(abs(r.observed_fm_am_r - np.cos(np.deg2rad(lag_deg))), 0.0, 0.03, f"r at {lag_deg} deg")
    assert not r.keep_mask[0] and not r.keep_mask[-1] and r.edge_trim_s > 0.1
    # antiphase: half a period, either sign
    y, tf, f0f, _ = _tone(am=0.2, am_lag_deg=180.0)
    r = _run(y, tf, f0f)
    _check(abs(r.observed_fm_am_lag_s), 0.087, 0.092, "lag at 180 deg")
    _check(r.observed_fm_am_r, -1.0, -0.98, "r at 180 deg")
    # missing input -> NaN, never 0
    assert np.isnan(sfm.am_lag_after_fm_s(np.zeros(100), np.ones(100), 200.0))
    assert np.isnan(sfm._plv_p_value(np.nan, 10)) and np.isnan(sfm._r_p_value(0.5, np.nan))


def test_figure_renders(tmp_dir=None):
    import tempfile
    import os
    y, tf, f0f, _ = _tone(resonator=(700.0, 80.0))
    r = _run(y, tf, f0f)
    with tempfile.TemporaryDirectory() as d:
        p = sfm.plot_source_filter_amfm_panel(r, filename="x.wav", save_path=os.path.join(d, "a.png"))
        assert os.path.getsize(p) > 10000
        t, f0 = _contour(dur=3.0)
        q = rp.plot_research_profile_panel(_profile(t, f0), filename="x.wav", save_path=os.path.join(d, "b.png"))
        assert os.path.getsize(q) > 10000
        t, f0 = _contour(dur=0.5)
        q = rp.plot_research_profile_panel(_profile(t, f0), filename="x.wav", save_path=os.path.join(d, "c.png"))
        assert os.path.getsize(q) > 10000


# ----------------------------------------------------------------------------
# Research profile
# ----------------------------------------------------------------------------
GUI_OPTS = {"resample_method": "linear", "peak_prominence_cents": 8.0, "peak_distance_samples": 5,
            "bandpass_low_hz": 2.0, "bandpass_high_hz": 15.0, "bandpass_order": 4, "min_cycles_for_analysis": 6}


def _contour(dur=4.0, rate=5.5, extent=50.0, env=None, rate_cv=0.0, ext_cv=0.0, drift=0.0, noise=0.0, seed=0,
             return_truth=False):
    """F0 (220 Hz) with per-cycle random rate and extent (CV as a fraction),
    optional envelope env(u), u in [0, 1], pitch glide (cents/s) and noise (cents)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur + 1e-9, 0.005)
    ncyc = int(dur * rate * 2) + 4
    r_c = np.clip(rate * (1 + rate_cv * rng.standard_normal(ncyc)), 0.5 * rate, 1.5 * rate)
    a_c = np.clip(extent * (1 + ext_cv * rng.standard_normal(ncyc)), 0.1 * extent, 3 * extent)
    bounds = np.concatenate([[0.0], np.cumsum(1.0 / r_c)])
    cyc = np.clip(np.searchsorted(bounds, t, side="right") - 1, 0, ncyc - 1)
    ph = 2 * np.pi * (cyc + (t - bounds[cyc]) * r_c[cyc])
    amp = np.interp(t, 0.5 * (bounds[:-1] + bounds[1:]), a_c)
    if env is not None:
        amp = amp * env(t / dur)
    c = amp * np.sin(ph) + drift * t
    f0 = 220.0 * 2.0 ** (c / 1200.0)
    if noise:
        f0 = f0 * 2.0 ** (noise * np.random.default_rng(1000 + seed).standard_normal(t.size) / 1200.0)
    if return_truth:
        peaks = bounds[:-1] + 0.25 / r_c
        return t, f0, peaks[(peaks > 0.1) & (peaks < dur - 0.1)]
    return t, f0


def _profile(t, f0):
    return rp.analyze_research_profile(t, f0, filename="synthetic.wav", options=dict(GUI_OPTS))


def test_regular_vibrato_values_unchanged():
    for rate in (4.0, 5.5, 7.0, 8.0):
        for extent in (15.0, 50.0, 100.0):
            t, f0 = _contour(rate=rate, extent=extent)
            r = _profile(t, f0)
            _check(r.full_mean_rate_hz / rate, 0.998, 1.002, f"rate {rate}")
            _check(r.full_mean_hoe_cents / extent, 0.998, 1.002, f"HoE {extent}")
            _check(r.full_mean_rhe_cents / extent, 0.998, 1.002, f"rHE {extent}")
            _check(r.full_cv_rate_percent, 0.0, 0.6, "CV rate, regular")
            _check(r.full_cv_hoe_percent, 0.0, 0.2, "CV HoE, regular")
            assert r.profile_label == "steady_plateau_excerpt" and r.profile_confidence == "clear", r.profile_label
            assert r.qc_flags == [], r.qc_flags


def test_d11_irregular_vibrato_is_not_steady():
    counts = []
    for ext_cv, rate_cv in ((0.0, 0.0), (0.10, 0.05), (0.20, 0.10), (0.35, 0.15), (0.50, 0.20)):
        c = Counter()
        for dur in (3.0, 5.0):
            for seed in range(20):
                t, f0 = _contour(dur=dur, rate_cv=rate_cv, ext_cv=ext_cv, seed=seed)
                c[_profile(t, f0).profile_label] += 1
        counts.append(c)
    frag = [c["fragmented_multiphase"] for c in counts]
    steady = [c["steady_plateau_excerpt"] for c in counts]
    assert frag[0] == 0 and steady[0] == 40, counts[0]
    assert all(b >= a for a, b in zip(frag, frag[1:])), f"'fragmented' must not decrease with irregularity: {frag}"
    assert frag[3] >= 36 and frag[4] >= 38, frag
    assert steady[3] <= 2 and steady[4] == 0, steady
    # extent 10 -> 75 -> 13 cents with irregular cycles is not a plateau
    t, f0 = _contour(dur=4.0, rate_cv=0.10, ext_cv=0.25, seed=5,
                     env=lambda u: np.clip(np.minimum(u, 1 - u) / 0.2, 0.25, 1))
    r = _profile(t, f0)
    assert r.profile_label != "steady_plateau_excerpt" and r.hoe_trend_label != "steady_plateau", r.profile_label
    _check(r.hoe_trend_summary.plateau_score, 0.0, 0.6, "whole-span plateau score")


def test_d12_short_excerpt_label_reachable():
    for dur in (0.3, 0.45, 0.55, 0.65, 0.9):
        t, f0 = _contour(dur=dur)
        r = _profile(t, f0)
        assert r.profile_label == "uncertain_short_excerpt", (dur, r.profile_label)
        assert "too_few_cycles" in r.qc_flags
        d = rp.research_profile_result_to_dict(r)
        assert d["Research_ProfileConfidence"] == "not_available"
    t, f0 = _contour(dur=0.45)
    r = _profile(t, f0)
    assert np.isnan(r.full_mean_rate_hz) and np.isnan(r.full_mean_hoe_cents) and np.isnan(r.steady_mean_hoe_cents)
    assert rp.profile_series_to_dataframe(r).empty
    t, f0 = _contour(dur=1.5)
    assert _profile(t, f0).profile_label == "steady_plateau_excerpt"


def test_d13_label_stable_under_2_cent_noise():
    cases = {
        "flat": dict(),
        "ramp 35->65 cents": dict(env=lambda u: (35 + 30 * u) / 50),
        "rise then plateau": dict(env=lambda u: np.clip(u / 0.3, 0.2, 1)),
        "irregular (extent CV 20 %, rate CV 8 %)": dict(ext_cv=0.2, rate_cv=0.08),
        "irregular (extent CV 35 %, rate CV 15 %)": dict(ext_cv=0.35, rate_cv=0.15),
    }
    expected = {"flat": "steady_plateau_excerpt", "ramp 35->65 cents": "monotonic_increase",
                "rise then plateau": "rising_to_plateau",
                "irregular (extent CV 35 %, rate CV 15 %)": "fragmented_multiphase"}
    for name, kw in cases.items():
        c = Counter()
        flagged = 0
        for seed in range(40):
            t, f0 = _contour(dur=5.0, noise=2.0, **dict(kw, seed=3))
            f0 = f0 * 2.0 ** (2.0 * np.random.default_rng(100 + seed).standard_normal(f0.size) / 1200.0)
            r = _profile(t, f0)
            c[r.profile_label] += 1
            flagged += "borderline_label" in r.qc_flags
        top, n_top = c.most_common(1)[0]
        assert n_top >= 38, f"{name}: label split {dict(c)}"
        if name in expected:
            assert top == expected[name], f"{name}: {dict(c)}"
        if n_top < 40:
            assert flagged >= 40 - n_top, f"{name}: split {dict(c)} without the borderline flag"


def test_d14_cv_hoe_not_inflated_by_glide():
    for drift in (0.0, 100.0, 200.0, 400.0):
        t, f0 = _contour(drift=drift)
        r = _profile(t, f0)
        _check(r.full_cv_hoe_percent, 0.0, 1.0, f"CV HoE with a {drift} cents/s glide")
        _check(r.full_mean_hoe_cents, 49.0, 50.5, f"mean HoE with a {drift} cents/s glide")
        assert r.profile_label == "steady_plateau_excerpt", (drift, r.profile_label)


def test_d15_cv_rate_from_non_overlapping_cycles():
    for cv in (0.05, 0.10):
        truth, got = [], []
        for seed in range(20):
            t, f0, peaks = _contour(dur=6.0, rate_cv=cv, seed=seed, return_truth=True)
            r_true = 1.0 / np.diff(peaks)
            truth.append(100 * np.std(r_true, ddof=1) / np.mean(r_true))
            got.append(_profile(t, f0).full_cv_rate_percent)
        _check(np.mean(got) / np.mean(truth), 0.95, 1.08, f"CV rate / truth at {cv}")


def test_d16_cycle_counts_are_full_cycles():
    t, f0 = _contour(dur=3.0)
    r = _profile(t, f0)
    _check(r.n_full_cycles, 15.0, 17.0, "full cycles in 3 s at 5.5 Hz")
    ph = [p for p in r.phases if p.name == "steady_core"][0]
    _check(ph.n_cycles, 13.0, 17.0, "steady-core full cycles")
    assert ph.n_half_cycles == int(round(2 * ph.n_cycles))
    df = rp.profile_segment_summary_to_dataframe(r)
    assert float(df["NumHalfCycles"].iloc[0]) == 2 * float(df["NumCycles"].iloc[0])


def test_straight_tone_before_vibrato():
    """1 s of straight tone, then a perfect 5.5 Hz / 50 cent vibrato (third pass).

    2.2.0 before this fix: the peak/trough envelopes were extrapolated into
    the straight tone (middle line thousands of cents away, reference pitch
    41 Hz), and the band-pass pre-ringing gave a first half-cycle of 25 cents.
    """
    t = np.arange(0.0, 4.0 + 1e-9, 0.005)
    c = np.where(t >= 1.0, 50.0 * np.sin(2 * np.pi * 5.5 * (t - 1.0)), 0.0)
    r = _profile(t, 220.0 * 2.0 ** (c / 1200.0))
    flat = r.times_uniform < 0.9
    _check(float(np.max(np.abs(r.centered_cents[flat]))), 0.0, 1.0, "contour re. middle line in the straight tone")
    _check(float(np.max(np.abs(r.reference_pitch_hz[flat] - 220.0))), 0.0, 0.2, "reference pitch in the straight tone")
    _check(float(np.nanmax(np.abs(r.centered_cents))), 49.0, 51.0, "largest excursion re. middle line")
    _check(float(r.hoe_cents[0]), 49.5, 50.5, "first half-cycle HoE")
    _check(float(np.min(r.rhe_cents)), 49.5, 50.5, "smallest rHE")
    _check(r.full_mean_hoe_cents, 49.9, 50.1, "mean HoE")
    _check(r.full_mean_rhe_cents, 49.9, 50.1, "mean rHE")
    _check(float(r.times_uniform[r.extrema_idx[0]]), 1.03, 1.06, "first extremum time")
    assert r.profile_label == "steady_plateau_excerpt" and r.qc_flags == [], (r.profile_label, r.qc_flags)
    # a vibrato that starts at t = 0 keeps its edge half-cycles
    t2, f02 = _contour(dur=4.0)
    r2 = _profile(t2, f02)
    assert r2.hoe_cents.size == 43, r2.hoe_cents.size


def test_shapes_and_scaling_thresholds():
    shapes = {
        "monotonic_increase": [lambda u: (20 + 60 * u) / 50, lambda u: (40 + 20 * u) / 50],
        "monotonic_decrease": [lambda u: (80 - 60 * u) / 50, lambda u: (60 - 20 * u) / 50],
        "rising_to_plateau": [lambda u: np.clip(u / 0.3, 0.2, 1)],
        "steady_to_release": [lambda u: np.clip((1 - u) / 0.3, 0.2, 1)],
        "rise_plateau_fall": [lambda u: np.clip(np.minimum(u, 1 - u) / 0.25, 0.2, 1)],
    }
    for label, envs in shapes.items():
        for env in envs:
            for extent in (25.0, 50.0, 100.0):          # the rules are relative to the extent
                t, f0 = _contour(dur=5.0, extent=extent, env=env)
                assert _profile(t, f0).profile_label == label, (label, extent, _profile(t, f0).profile_label)
    # a V-shaped extent with regular cycles is none of the patterns and is not called irregular
    t, f0 = _contour(dur=5.0, env=lambda u: 1.6 - np.clip(np.minimum(u, 1 - u) / 0.25, 0.2, 1) * 0.8)
    assert _profile(t, f0).profile_label == "uncertain_Profile"


def main():
    tests = [
        test_d01_time_offset_between_f0_and_audio,
        test_d02_fm_alone_is_not_am,
        test_d03_am_at_twice_the_vibrato_rate,
        test_d04_source_tilt_is_not_filter_am,
        test_d05_d10_prediction_near_a_resonance_and_top_harmonic,
        test_d06_explained_variance_fraction,
        test_d07_label_filter_only_and_crescendo,
        test_d08_scatter_r_is_observed_vs_predicted,
        test_d09_significance_and_reliability,
        test_edges_trimmed_and_lag_below_frame_step,
        test_regular_vibrato_values_unchanged,
        test_d11_irregular_vibrato_is_not_steady,
        test_d12_short_excerpt_label_reachable,
        test_d13_label_stable_under_2_cent_noise,
        test_d14_cv_hoe_not_inflated_by_glide,
        test_d15_cv_rate_from_non_overlapping_cycles,
        test_d16_cycle_counts_are_full_cycles,
        test_straight_tone_before_vibrato,
        test_shapes_and_scaling_thresholds,
        test_figure_renders,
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
    print(f"All {len(tests)} audit 2.2 AM/FM and profile checks passed.")


if __name__ == "__main__":
    main()
