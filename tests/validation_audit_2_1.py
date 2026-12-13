"""Regression checks for the VibratoScope 2.1.0 audit corrections.

Author: Tiago Lima Bicalho Cruz

Each check reproduces one error documented in the 2.1.0 audit with a
synthetic F0 contour of known rate, extent and shape, and verifies the
corrected behaviour. Run from the package root with:
    python tests/validation_audit_2_1.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core  # noqa: E402
import filters  # noqa: E402
import utils  # noqa: E402
import pitch  # noqa: E402
import vibrato_integrated_regularity as vir  # noqa: E402
from f0_noise_floor import tracker_noise_floor  # noqa: E402
from web_corefm import compute_web_corefm  # noqa: E402
from cycle_model import (  # noqa: E402
    shape_codebook,
    full_cycle_measurements,
    half_cycles_from_params,
    summarize_full_cycles,
)

FS = 100.0


def _contour(rate=5.5, ext=50.0, dur=3.0, shape="sine", rise=0.5, drift=0.0):
    t = np.arange(0.0, dur, 1.0 / 200.0)
    ph = 2.0 * np.pi * rate * t
    if shape == "sine":
        w = np.cos(ph)
    elif shape == "rise":
        # Piecewise-linear cycle: fall during (1 - rise), rise during rise.
        u = (ph / (2.0 * np.pi)) % 1.0
        w = np.where(u < 1 - rise, 1 - 2 * u / (1 - rise), -1 + 2 * (u - (1 - rise)) / rise)
    elif shape == "amp":
        w = np.cos(ph) + 0.3 * np.cos(2 * ph)
    else:
        raise ValueError(shape)
    return t, ext * w + drift * t


def _pipeline(t, cents, extent_mode="hoe", extremum_model="shape_adaptive"):
    tu, cu = utils.resample_to_uniform_time(t, cents, new_sr=int(FS), method="linear")
    cu = cu - np.nanmedian(cu)
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4,
                                              median_kernel_size=0)
    out = core.detect_vibrato_cycles(tu, cu, filt, prominence=5, distance=5, smoothing_window=3,
                                     extent_mode=extent_mode, extent_source="raw",
                                     rhe_window_size=5, extremum_model=extremum_model)
    _, _, _, ext, tv, rv, idx = out
    params = core.compute_cycle_parameters(tv, rv, ext, idx, extent_mode=extent_mode, rhe_window_size=5)
    params = core.filter_vibrato_cycles(params, 10.0, 300.0, 2.0, 15.0)
    params, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0)
    full = full_cycle_measurements(half_cycles_from_params(params), tu, cu)
    return params, summarize_full_cycles(full), idx


def _check(value, lo, hi, label):
    if not (np.isfinite(value) and lo <= value <= hi):
        raise AssertionError(f"{label}: got {value}, expected within [{lo}, {hi}]")


def test_sine_full_cycle_and_edges():
    """E4/E5: periodic sine, rate and low rate variability after edge guard."""
    params, fc, _ = _pipeline(*_contour())
    _check(fc["FullCycle_Rate_Hz"], 5.47, 5.53, "sine full-cycle rate")
    _check(fc["FullCycle_HalfExtent_cents"], 49.0, 51.0, "sine half-extent")
    _check(fc["FullCycle_Rate_CV_percent"], 0.0, 1.0, "sine full-cycle CV of rate")


def test_asymmetric_rise_extent_and_rate():
    """E3/E4: 25 % rise fraction. Legacy HoE was about 34 cents (true 50)."""
    params, fc, idx = _pipeline(*_contour(shape="rise", rise=0.25))
    assert idx.cycle_model_info["preserve_shape"], "asymmetric contour not recognized"
    _check(fc["FullCycle_HalfExtent_cents"], 45.0, 51.0, "asymmetric half-extent")
    _check(fc["FullCycle_Rate_Hz"], 5.47, 5.53, "asymmetric full-cycle rate")
    _check(fc["FullCycle_Rate_CV_percent"], 0.0, 1.5, "asymmetric full-cycle CV of rate")
    _check(fc["FullCycle_Period_Jitter_SameAnchor_percent"], 0.0, 1.5, "asymmetric same-anchor jitter")
    _check(fc["Shape_Duration_Asymmetry_percent"], -52.0, -38.0, "duration asymmetry")


def test_split_trough_timing():
    """Flat double trough (cos x + 0.3 cos 2x) must not create period jitter."""
    params, fc, _ = _pipeline(*_contour(shape="amp"))
    _check(fc["FullCycle_Rate_Hz"], 5.47, 5.53, "amplitude-asymmetric rate")
    _check(fc["FullCycle_Period_Jitter_SameAnchor_percent"], 0.0, 1.0, "amplitude-asymmetric jitter")
    _check(fc["Shape_Amplitude_Asymmetry_percent"], 20.0, 35.0, "amplitude asymmetry")


def test_rhe_with_drift():
    """E6: rHE must equal the half-extent under linear drift (legacy bias -18 %)."""
    for drift in (0.0, 100.0, 300.0):
        params, _, _ = _pipeline(*_contour(drift=drift), extent_mode="rhe")
        he = float(np.mean([p["half_extent_cents"] for p in params]))
        _check(he, 48.5, 51.5, f"rHE with drift {drift} c/s")


def test_gap_rule():
    """Half-cycles crossing an unsupported F0 gap longer than 20 ms are rejected."""
    tu = np.arange(0.0, 3.0, 1.0 / FS)
    cu = 50.0 * np.cos(2.0 * np.pi * 5.5 * tu)
    raw = cu.copy()
    gap = (tu >= 1.475) & (tu < 1.525)
    raw[gap] = np.nan
    filt = filters.preprocess_vibrato_contour(cu, fs=FS, lowcut=3.0, highcut=9.0, order=4,
                                              median_kernel_size=0)
    out = core.detect_vibrato_cycles(tu, raw, filt, extremum_model="shape_adaptive")
    idx = out[-1]
    ext = out[3]
    times = idx.refined_times
    crossing = [i for i in range(len(times) - 1) if times[i] < 1.475 and times[i + 1] > 1.525]
    assert crossing, "test setup: no half-cycle spans the gap"
    assert all(not np.isfinite(ext[i]) for i in crossing), "half-cycle across a 50 ms gap was kept"


def test_sample_entropy_template_count():
    """E10: Richman and Moorman use N - m templates for both lengths."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(30)
    m, r = 2, 0.2 * np.std(x)

    def count(k):
        templ = np.array([x[i:i + k] for i in range(len(x) - m)])
        c = 0
        for i in range(len(templ)):
            for j in range(i + 1, len(templ)):
                if np.max(np.abs(templ[i] - templ[j])) <= r:
                    c += 1
        return c

    ref = -np.log(count(m + 1) / count(m))
    got = utils.sample_entropy(x, m=m, r=r)
    _check(got, ref - 1e-9, ref + 1e-9, "SampEn template count")


def test_corefm_phase_scale_203():
    """E12: phase continuity is a 0-100 value; 0.5 must stay 0.5 (2.0.3 correction)."""
    t = np.linspace(0, 2, 401)
    base = dict(times_uniform=t, dynamic_rate_hz=np.full(t.size, 6.0),
                dynamic_extent_cents=np.full(t.size, 50.0),
                vibrato_component_cents=50 * np.sin(2 * np.pi * 6 * t),
                stability_index=80.0, fragmentation_index=0.0, phase_continuity_index=0.5)
    res = vir.integrated_regularity_result_to_dict(
        vir.analyze_integrated_vibrato_regularity(SimpleNamespace(**base)))
    _check(res["Integrated_Component_PhaseSlipContinuity"], 0.5 - 1e-9, 0.5 + 1e-9, "phase component")


def _synth_voice(f0=220.0, rate=5.5, ext=50.0, dur=3.0, sr=22050, nh=15):
    t = np.arange(int(dur * sr)) / sr
    f = f0 * 2.0 ** (ext * np.sin(2 * np.pi * rate * t) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum(10 ** (-12 * np.log2(h) / 20) * np.sin(h * ph) for h in range(1, nh + 1))
    return 0.8 * y / np.max(np.abs(y)), sr


def _fitted_extent(t, f0, rate):
    m = (t > 0.5) & (t < 2.5) & np.isfinite(f0)
    c = 1200 * np.log2(f0[m] / np.nanmedian(f0[m]))
    X = np.c_[np.sin(2 * np.pi * rate * t[m]), np.cos(2 * np.pi * rate * t[m]), np.ones(m.sum())]
    co = np.linalg.lstsq(X, c, rcond=None)[0]
    return float(np.hypot(co[0], co[1]))


def test_pitch_tracker_extent():
    """E1/E8: pYIN frame and harmonic-fallback window no longer attenuate extent."""
    y, sr = _synth_voice()
    t, f0 = pitch.extract_pitch_with_yin(y, sr, 50.0, 1500.0)
    _check(_fitted_extent(np.asarray(t), np.asarray(f0), 5.5), 47.0, 51.0, "pYIN fitted extent")
    th, fh, hn = pitch.extract_harmonic_pitch(y, sr, f0_est=220.0)
    _check(_fitted_extent(np.asarray(th), np.asarray(fh) / hn, 5.5), 46.0, 51.0, "harmonic fallback extent")


def test_noise_floor_estimator():
    """Noise SD of white noise added to a vibrato contour is recovered within 10 %."""
    t = np.arange(0, 3, 0.005)
    est = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        c = 50 * np.sin(2 * np.pi * 5.5 * t) + 2.0 * rng.standard_normal(t.size)
        est.append(tracker_noise_floor(c, 200.0)["sigma_cents"])
    _check(float(np.mean(est)), 1.8, 2.2, "noise floor SD")


def _full_cycles(t, c):
    params, _, _ = _pipeline(t, c)
    tu, cu = utils.resample_to_uniform_time(t, c, new_sr=int(FS), method="linear")
    return tu, cu, full_cycle_measurements(half_cycles_from_params(params), tu, cu)


def test_shape_codebook():
    """A fixed asymmetric shape is one shape; strictly alternating shapes are two, in order."""
    tu, cu, full = _full_cycles(*_contour(shape="rise", rise=0.25))
    assert shape_codebook(tu, cu, full)["Shape_Codebook_Pattern"] == "single repeated shape"
    t = np.arange(0, 3, 1 / 200)
    ph = 5.5 * t
    r = np.where(np.floor(ph).astype(int) % 2 == 0, 0.3, 0.7)
    u = ph % 1
    c = 50 * np.where(u < 1 - r, 1 - 2 * u / (1 - r), -1 + 2 * (u - (1 - r)) / r)
    tu, cu, full = _full_cycles(t, c)
    assert shape_codebook(tu, cu, full)["Shape_Codebook_Pattern"] == "two shapes, predictable order"


def test_web_corefm_asymmetric():
    """E2: the web 0.9.9 index does not penalize a fixed asymmetric shape."""
    t, c = _contour(shape="rise", rise=0.25)
    tu, cu, full = _full_cycles(t, c)
    f0 = 220.0 * 2.0 ** (c / 1200.0)
    res = compute_web_corefm(full, t, f0, [(0.0, 3.0)])
    _check(res["CoreFM_Web099"], 95.0, 100.0, "web Core FM, 25 % rise")


def _amfm_tone(kind, lag_s=0.0, sr=22050, dur=3.0, rate=5.5, ext=50.0, f0b=220.0):
    t = np.arange(int(dur * sr)) / sr
    f = f0b * 2 ** (ext * np.sin(2 * np.pi * rate * t) / 1200)
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum(np.sin(h * ph) / h ** 0.5 for h in range(1, 13))
    if kind == "source":
        y = y * (1 + 0.2 * np.sin(2 * np.pi * rate * (t - lag_s)))
    tf = np.arange(0, dur, 0.005)
    fm = ext * np.sin(2 * np.pi * rate * tf)
    return y / np.max(np.abs(y)), sr, tf, f0b * 2 ** (fm / 1200), fm


def test_amfm_source_lag_and_label():
    """Common (source) AM delayed by 40 ms: lag +0.040 s in both modules, residual label."""
    import vibrato_source_filter_amfm as sfm
    import vibrato_dynamics as dyn
    y, sr, tf, f0, fm = _amfm_tone("source", lag_s=0.04)
    r = sfm.analyze_source_filter_amfm(y, sr, tf, f0, fm)
    _check(r.observed_fm_am_lag_s, 0.035, 0.045, "source-filter AM lag")
    assert r.interpretation_label == "mostly_residual_or_unexplained_am", r.interpretation_label
    d = dyn.analyze_vibrato_dynamics(tf, f0, audio_signal=y, sr=sr,
                                     options=dict(compute_amplitude_coupling=True))
    _check(d.amplitude_coupling_lag_s, 0.035, 0.045, "dynamics AM lag")
    _check(d.amfm_phase_lag_degrees, 70.0, 89.0, "dynamics AM/FM phase lag")


def test_amfm_no_am():
    """FM without AM on a flat spectrum must not be reported as AM."""
    import vibrato_source_filter_amfm as sfm
    y, sr, tf, f0, fm = _amfm_tone("none")
    r = sfm.analyze_source_filter_amfm(y, sr, tf, f0, fm)
    assert r.interpretation_label == "low_am_or_undetermined", r.interpretation_label


def test_regularity_pca_matches_reference():
    """Batch PCA equals an independent SVD of the z-scored features (up to sign)."""
    import pandas as pd
    import regularity
    rng = np.random.default_rng(5)
    cols = ["Regularity_MeanRate_Hz", "Regularity_MeanExtent_cents", "Regularity_Jitter_Local_%",
            "Regularity_Shimmer_Local_%", "Regularity_SampEn", "Regularity_DET", "Regularity_L"]
    X = rng.standard_normal((25, 7)) @ rng.standard_normal((7, 7))
    res = regularity.fit_batch_regularity_pca(pd.DataFrame(X, columns=cols))
    Z = (X - X.mean(0)) / X.std(0)
    ev = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
    _check(float(np.max(np.abs(res["explained_variance"] - ev))), 0.0, 1e-9, "PCA eigenvalues")
    L = res["loadings"]
    idx = np.argmax(np.abs(L), axis=0)
    assert np.all(L[idx, np.arange(L.shape[1])] > 0), "PCA sign convention"


def _research(c, t):
    import research_profile as rp
    return rp.analyze_research_profile(t, 220.0 * 2 ** (c / 1200.0), "test")


def test_research_profile_rate_drift_and_trend():
    """Research profile: full-period rate, steady core under drift, rate-trend units."""
    t = np.arange(0, 4, 0.005)
    ph = 2 * np.pi * 5.5 * t
    u = (ph / (2 * np.pi)) % 1
    w = np.where(u < 0.75, 1 - 2 * u / 0.75, -1 + 2 * (u - 0.75) / 0.25)
    r = _research(50 * w, t)
    _check(r.full_mean_rate_hz, 5.45, 5.55, "research rate, 25 % rise")
    _check(r.full_cv_rate_percent, 0.0, 1.5, "research CV rate, 25 % rise")
    r = _research(50 * np.sin(ph) + 200 * t, t)
    assert "no_steady_core" not in r.qc_flags, "steady vibrato with drift has no steady core"
    r = _research(50 * np.sin(2 * np.pi * np.cumsum(5 + 0.5 * t) * 0.005), t)
    assert r.rate_trend_label == "monotonic_increase", r.rate_trend_label


def _dynamics(contour_cents, options=None, seconds=3.0):
    import io
    import contextlib
    import vibrato_dynamics as vd
    t = np.arange(0.0, seconds, 0.01)
    f0 = 220.0 * 2.0 ** (contour_cents(t) / 1200.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return vd.analyze_vibrato_dynamics(t, f0, options=options), t


def test_dynamics_stationary_and_asymmetric():
    # C18-C20: stable statistics, RFC and phase-slip detection.
    sine = lambda t: 50.0 * np.sin(2 * np.pi * 5.5 * t)
    r, _ = _dynamics(sine)
    assert abs(r.stable_mean_rate_hz - 5.5) < 0.02
    assert abs(r.stable_mean_extent_cents - 50.0) < 1.0
    assert r.stable_cv_rate_percent < 1.0 and r.stable_cv_extent_percent < 1.5
    assert abs(r.stable_mean_abs_rfc_cents_per_s - 4 * 50 * 5.5) / 1100.0 < 0.04
    h2 = lambda t: 50.0 * (np.cos(2 * np.pi * 5.5 * t) + 0.3 * np.cos(4 * np.pi * 5.5 * t))
    r, _ = _dynamics(h2)
    assert r.stable_cv_rate_percent < 3.0 and r.stability_index > 90.0
    assert r.phase_slip_count == 0
    half_slip = lambda t: 50.0 * np.sin(2 * np.pi * 5.5 * t + np.pi * (t > 1.5))
    r, _ = _dynamics(half_slip)
    assert r.phase_slip_count >= 1


def test_dynamics_2_0_3_compatibility_options():
    import vibrato_dynamics as vd
    h2 = lambda t: 50.0 * (np.cos(2 * np.pi * 5.5 * t) + 0.3 * np.cos(4 * np.pi * 5.5 * t))
    r, _ = _dynamics(h2, options=dict(vd.DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS))
    # 2.0.3 definitions report this periodic waveform as unstable.
    assert r.stable_cv_rate_percent > 10.0


def test_modulation_shape_frequency_and_asymmetry():
    # C21-C22: grid stretch of the modulation spectrum and edge asymmetry.
    import vibrato_modulation_shape as vms
    t = np.arange(0.0, 3.0, 0.01)
    for f in (4.1, 5.5, 7.7):
        spec = vms.compute_modulation_spectrum(t, 50.0 * np.sin(2 * np.pi * f * t))
        assert abs(spec["dominant_mod_freq_hz"] - f) < 0.005
    r, _ = _dynamics(lambda tt: 50.0 * np.sin(2 * np.pi * 5.5 * tt))
    shape = vms.analyze_modulation_shape_from_dynamics(r)
    assert shape.pos_neg_asymmetry_percent < 1.5
    assert shape.shape_label == "sinusoidal_like"


def test_corefm_period_synchronous_default():
    # C21: official Core FM definition from 2.1.0 (period-synchronous tracks).
    import io
    import contextlib
    import vibrato_dynamics as vd
    opts = dict(vd.DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS)
    h2 = lambda t: 50.0 * (np.cos(2 * np.pi * 5.5 * t) + 0.3 * np.cos(4 * np.pi * 5.5 * t))
    scores = []
    for sync in (False, True):
        r, _ = _dynamics(h2, options=dict(opts, period_synchronous_tracks=sync))
        with contextlib.redirect_stdout(io.StringIO()):
            ir = vir.analyze_integrated_vibrato_regularity(
                r, None, options={"rolling_window_s": 0.5, "rolling_step_s": 0.1,
                                  "rolling_min_valid_fraction": 0.5})
        scores.append(ir.core_fm_regularity_index)
    assert scores[0] < 60.0 and scores[1] > 90.0


def test_options_dialog_keeps_enabled_modules():
    # C24: yes/no options stored as booleans must survive reopening the
    # Analysis Options dialog (they were reset to "no" before 2.1.0 release).
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    import gui_pyside6_fixed as g
    opts = g.VibratoGUI.get_default_analysis_options(SimpleNamespace())
    keys = ["enable_source_filter_amfm", "enable_research_profile", "enable_modulation_shape"]
    parent = QWidget()
    for value in (True, False):
        opts.update({k: value for k in keys})
        dialog = g.AnalysisOptionsDialog(parent, opts)
        dialog.on_ok()
        assert all(dialog.result[k] is value for k in keys)


def test_octave_guard_rule():
    """C25: a contour on the third harmonic is repeated in a range around the reference."""
    y, sr = _synth_voice(dur=2.0)
    t = np.arange(0.0, 2.0, 0.005)
    true = 220.0 * 2.0 ** (50.0 * np.sin(2 * np.pi * 5.5 * t) / 1200.0)
    calls = []

    def harmonic_tracker(lo, hi):
        calls.append((lo, hi))
        return t, (3.0 * true if hi > 700.0 else true).copy(), {}

    (_, f0, _), info = pitch._run_with_octave_guard(harmonic_tracker, y, sr, 50.0, 1500.0)
    assert info["status"] == "corrected" and info["applied"] and len(calls) == 2
    _check(float(np.median(f0)), 215.0, 225.0, "octave guard corrected median F0")
    _check(info["off_fraction_first_pass"], 0.99, 1.0, "octave guard first-pass fraction")
    _check(info["search_floor_hz"], 0.75 * 220.0, 213.0, "octave guard floor")
    _check(info["search_ceiling_hz"], 227.0, 1.5 * 220.0, "octave guard ceiling")

    def good_tracker(lo, hi):
        calls.append((lo, hi))
        return t, true.copy(), {}

    calls.clear()
    (_, f0, _), info = pitch._run_with_octave_guard(good_tracker, y, sr, 50.0, 1500.0)
    assert info["status"] == "agrees" and not info["applied"] and len(calls) == 1
    assert np.array_equal(f0, true)

    (_, f0, _), info = pitch._run_with_octave_guard(harmonic_tracker, y, sr, 50.0, 1500.0, enabled=False)
    assert info["status"] == "disabled" and not info["applied"]
    _check(float(np.median(f0)), 650.0, 670.0, "octave guard disabled median F0")

    lo, hi = pitch._octave_guard_range(np.array([200.0, 220.0]), 50.0, 1500.0)
    _check(lo, 181.6, 181.7, "narrow-contour floor")
    _check(hi, 256.9, 257.0, "narrow-contour ceiling")
    lo, hi = pitch._octave_guard_range(np.array([200.0, 400.0]), 50.0, 1500.0)
    _check(lo, 150.0, 150.0, "wide-contour floor")
    _check(hi, 600.0, 600.0, "wide-contour ceiling")


def test_octave_guard_pyin_dominant_harmonic():
    """C25: pYIN follows a dominant third harmonic; the guard returns the fundamental."""
    sr = 22050
    t = np.arange(int(3.0 * sr)) / sr
    f = 349.0 * 2.0 ** (50.0 * np.sin(2 * np.pi * 5.5 * t) / 1200.0)
    ph = 2 * np.pi * np.cumsum(f) / sr
    amps = {1: 0.1, 2: 0.15, 3: 1.0, 4: 0.1, 5: 0.1, 6: 0.3, 7: 0.1, 8: 0.1, 9: 0.1}
    y = sum(a * np.sin(h * ph) for h, a in amps.items())
    y = 0.8 * y / np.max(np.abs(y))

    _, f0 = pitch.extract_pitch_with_yin(y, sr, 50.0, 1500.0, octave_guard=False)
    _check(float(np.nanmedian(f0)), 3 * 349.0 * 0.97, 3 * 349.0 * 1.03, "pYIN first pass (third harmonic)")
    assert pitch.LAST_OCTAVE_GUARD_INFO["status"] == "disabled"

    tg, fg = pitch.extract_pitch_with_yin(y, sr, 50.0, 1500.0)
    info = dict(pitch.LAST_OCTAVE_GUARD_INFO)
    assert info["status"] == "corrected" and info["tracker"] == "yin", info
    _check(float(np.nanmedian(fg)), 345.0, 353.0, "pYIN guarded median F0")
    _check(_fitted_extent(np.asarray(tg), np.asarray(fg), 5.5), 46.0, 51.0, "pYIN guarded fitted extent")

    # A voice that pYIN tracks correctly is returned unchanged.
    yv, srv = _synth_voice()
    _, f_off = pitch.extract_pitch_with_yin(yv, srv, 50.0, 1500.0, octave_guard=False)
    _, f_on = pitch.extract_pitch_with_yin(yv, srv, 50.0, 1500.0)
    assert pitch.LAST_OCTAVE_GUARD_INFO["status"] == "agrees"
    assert np.array_equal(np.nan_to_num(f_off), np.nan_to_num(f_on))


def main():
    tests = [
        test_sine_full_cycle_and_edges,
        test_asymmetric_rise_extent_and_rate,
        test_split_trough_timing,
        test_rhe_with_drift,
        test_gap_rule,
        test_sample_entropy_template_count,
        test_corefm_phase_scale_203,
        test_pitch_tracker_extent,
        test_noise_floor_estimator,
        test_shape_codebook,
        test_web_corefm_asymmetric,
        test_amfm_source_lag_and_label,
        test_amfm_no_am,
        test_regularity_pca_matches_reference,
        test_research_profile_rate_drift_and_trend,
        test_dynamics_stationary_and_asymmetric,
        test_dynamics_2_0_3_compatibility_options,
        test_modulation_shape_frequency_and_asymmetry,
        test_corefm_period_synchronous_default,
        test_options_dialog_keeps_enabled_modules,
        test_octave_guard_rule,
        test_octave_guard_pyin_dominant_harmonic,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} audit regression checks passed.")


if __name__ == "__main__":
    main()
