"""Regression checks for the VibratoScope 2.2.0 audit corrections of
vibrato_modulation_shape.py (D1-D12) and vibrato_complexity.py (C2-C4).

Author: Tiago Lima Bicalho Cruz

Each check uses a synthetic modulator of known rate, harmonic content and
rise fraction and compares the corrected value with the known truth.  Run
from the package root with:
    python tests/audit_2_2_modulation_shape.py
"""
from __future__ import annotations

import io
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import vibrato_modulation_shape as vms  # noqa: E402

RATE = 5.5
EXTENT = 50.0


# ---------------------------------------------------------------------------
# Synthetic modulators (cents)
# ---------------------------------------------------------------------------

def _t(seconds=3.0, fs=100.0):
    return np.arange(int(round(seconds * fs)) + 1) / fs


def _sine(t, rate=RATE):
    return EXTENT * np.cos(2 * np.pi * rate * t)


def _h2(t, rate=RATE, a2=0.2, phase2=0.0):
    th = 2 * np.pi * rate * t
    return EXTENT * (np.cos(th) + a2 * np.cos(2 * th + phase2))


def _triangle(t, rise=0.7, rate=RATE):
    """Rises from -EXTENT to +EXTENT during `rise` of the period, then falls."""
    u = (rate * t) % 1.0
    return np.where(u < rise, -EXTENT + 2 * EXTENT * u / rise,
                    EXTENT - 2 * EXTENT * (u - rise) / (1 - rise))


def _jittered_phase(t, sd, seed, rate=RATE):
    """Phase with a new random rate (SD = sd x rate) in every cycle."""
    rng = np.random.default_rng(seed)
    step = 1e-4
    fine = np.arange(0.0, t[-1] + 0.5, step)
    ph = np.zeros_like(fine)
    cur, nxt = 0.0, 2 * np.pi
    r = rate * (1 + sd * rng.standard_normal())
    for i in range(1, fine.size):
        cur += 2 * np.pi * r * step
        if cur >= nxt:
            r = rate * (1 + sd * rng.standard_normal())
            nxt += 2 * np.pi
        ph[i] = cur
    return np.interp(t, fine, ph)


def _noise(t, sd, seed):
    return np.random.default_rng(seed).standard_normal(t.size) * sd


def _direct(t, x, **options):
    """Module alone: the same contour as vibrato-band and shape component."""
    return vms.analyze_vibrato_modulation_shape(t, x, options=options or None)


def _program(t, x, **options):
    """Program path: vibrato_dynamics result -> modulation shape, GUI options."""
    import vibrato_dynamics as vd
    f0 = 220.0 * 2.0 ** (np.asarray(x) / 1200.0)
    with contextlib.redirect_stdout(io.StringIO()):
        dyn = vd.analyze_vibrato_dynamics(t, f0, options={"compute_amplitude_coupling": False})
    opts = {"min_mod_freq_hz": 2.0, "max_mod_freq_hz": 15.0, "compute_rolling_shape": True,
            "rolling_window_s": 0.80, "rolling_step_s": 0.10}
    opts.update(options)
    return vms.analyze_modulation_shape_from_dynamics(dynamics_result=dyn, filename="x.wav", options=opts)


def _close(value, target, tol, label):
    assert np.isfinite(value) and abs(value - target) <= tol, f"{label}: {value} (expected {target} +/- {tol})"


# ---------------------------------------------------------------------------
# D1 - window leakage is not a second component
# ---------------------------------------------------------------------------

def test_d1_no_second_component_for_pure_sinusoid():
    for seconds in (0.8, 1.0, 1.5, 3.0, 8.0):
        t = _t(seconds)
        s = vms.compute_modulation_spectrum(t, _sine(t))
        assert np.isnan(s["second_mod_freq_hz"]), f"{seconds} s: second at {s['second_mod_freq_hz']} Hz"
        assert np.isnan(s["second_power"]) and np.isnan(s["second_band_power_fraction"])
        assert s["second_to_dominant_power_ratio"] == 0.0
        assert s["dominant_vs_second_purity_ratio"] == 1.0
        assert s["dominant_band_power_fraction"] > 0.99, f"{seconds} s: band {s['dominant_band_power_fraction']}"
    # A real second harmonic is found even in a 1-s excerpt.
    t = _t(1.0)
    s = vms.compute_modulation_spectrum(t, _h2(t))
    _close(s["second_mod_freq_hz"], 2 * RATE, 0.1, "1 s second frequency")
    _close(s["second_to_dominant_power_ratio"], 0.04, 0.003, "1 s H2 power ratio")
    # A non-harmonic component 3 Hz above the dominant, 30 % amplitude.
    t = _t(3.0)
    s = vms.compute_modulation_spectrum(t, _sine(t) + 0.3 * EXTENT * np.cos(2 * np.pi * 8.5 * t + 1.0))
    _close(s["second_mod_freq_hz"], 8.5, 0.05, "independent component frequency")
    _close(s["second_to_dominant_power_ratio"], 0.09, 0.005, "independent component power ratio")
    _close(s["dominant_vs_second_purity_ratio"], 1 / 1.09, 0.005, "purity")


# ---------------------------------------------------------------------------
# D2 - rolling window long enough to resolve what it reports
# ---------------------------------------------------------------------------

def test_d2_rolling_window_in_periods():
    t = _t(4.0)
    r = _direct(t, _sine(t), rolling_window_s=0.80)
    _close(r.rolling_window_periods, 6.0, 0.05, "rolling window (periods)")
    _close(r.rolling_window_s_used, 6.0 / RATE, 0.02, "rolling window (s)")
    assert r.rolling_centers_s.size >= 5
    assert np.min(r.rolling_dominant_band_power_fraction) > 0.99
    assert np.all(r.rolling_purity_ratio == 1.0)
    assert np.max(r.rolling_spectral_entropy) < 0.02
    assert np.max(np.abs(r.rolling_dominant_freq_hz - RATE)) < 0.01
    # The 20 % second harmonic is now visible in the rolling purity.
    r2 = _direct(t, _h2(t), rolling_window_s=0.80)
    _close(float(np.mean(r2.rolling_purity_ratio)), 1 / 1.04, 0.01, "rolling purity with H2")
    # A longer user window is respected.
    r3 = _direct(t, _sine(t), rolling_window_s=2.0)
    _close(r3.rolling_window_s_used, 2.0, 1e-9, "user rolling window")


# ---------------------------------------------------------------------------
# D3 - harmonic content is measured in a band that keeps harmonics 2 and 3
# ---------------------------------------------------------------------------

def test_d3_second_harmonic_recovered_at_all_rates():
    t = _t(3.0)
    for rate in (4.5, 5.5, 6.5, 7.0, 7.4, 8.0):
        r = _program(t, _h2(t, rate))
        _close(r.second_mod_freq_hz, 2 * rate, 0.06, f"{rate} Hz: second frequency")
        _close(r.second_to_dominant_power_ratio, 0.040, 0.002, f"{rate} Hz: H2/H1 power ratio")
        _close(r.harmonic2_amplitude_ratio, 0.20, 0.01, f"{rate} Hz: H2/H1 amplitude ratio")
        assert r.analysis_band_high_hz >= 3.0 * rate, f"{rate} Hz: band ends at {r.analysis_band_high_hz}"
    # Known phase of the second harmonic relative to the fundamental.
    r = _program(t, _h2(t, phase2=0.0))
    _close(r.harmonic2_phase_rad, 0.0, 0.03, "H2 phase (cos + 0.2 cos 2x)")
    th = 2 * np.pi * RATE * t
    r = _program(t, EXTENT * (np.sin(th) + 0.2 * np.sin(2 * th)))
    _close(r.harmonic2_phase_rad, np.pi / 2, 0.03, "H2 phase (sin + 0.2 sin 2x)")
    # Third harmonic of a symmetric triangle: 1/9 of the fundamental.
    r = _program(t, _triangle(t, rise=0.5))
    _close(r.harmonic3_amplitude_ratio, 1.0 / 9.0, 0.01, "H3/H1 of a triangle")
    assert r.harmonic2_amplitude_ratio < 0.01


# ---------------------------------------------------------------------------
# D4 - edge transient excluded from cycle shapes and asymmetries
# ---------------------------------------------------------------------------

def test_d4_edge_transient_excluded():
    t = _t(3.0)
    transient = 60.0 * np.exp(-t / 0.07) - 45.0 * np.exp(-(t[-1] - t) / 0.07)
    r = _direct(t, _sine(t) + transient)
    assert abs(r.pos_neg_asymmetry_percent) < 0.5, r.pos_neg_asymmetry_percent
    assert abs(r.crest_trough_asymmetry_percent) < 0.5, r.crest_trough_asymmetry_percent
    assert abs(r.slope_rise_fall_asymmetry_percent) < 1.0, r.slope_rise_fall_asymmetry_percent
    _close(r.edge_guard_s, 0.5, 1e-9, "edge guard")
    # 3 s - 2 x 0.5 s leaves 2 s = 11 periods -> 10 complete cycles.
    assert 9 <= r.n_shape_cycles <= 11, r.n_shape_cycles
    centred = r.cycle_waveforms - r.cycle_waveforms.mean(axis=1, keepdims=True)
    assert np.max(np.abs(centred.max(axis=1) - EXTENT)) < 0.5, "a cycle still carries the transient"
    assert r.shape_label == "sinusoidal_like"
    # Program path, pure sinusoid: no false asymmetry.
    p = _program(t, _sine(t))
    assert abs(p.pos_neg_asymmetry_percent) < 0.5, p.pos_neg_asymmetry_percent
    assert abs(p.crest_trough_asymmetry_percent) < 0.5, p.crest_trough_asymmetry_percent
    # Too short for three cycles away from the edges: no numbers, not wrong numbers.
    t1 = _t(1.0)
    s = _program(t1, _sine(t1))
    assert s.shape_label == "insufficient_data" and s.reliability_label == "low"
    for name in ("pos_neg_asymmetry_percent", "crest_trough_asymmetry_percent",
                 "slope_rise_fall_asymmetry_percent", "sine_template_correlation",
                 "waveform_similarity_mean", "modulation_half_range_cents"):
        assert np.isnan(getattr(s, name)), f"{name} = {getattr(s, name)} for a 1-s excerpt"
    _close(s.dominant_mod_freq_hz, RATE, 0.02, "1 s dominant frequency")


# ---------------------------------------------------------------------------
# D5 - rise/fall asymmetry robust to noise and to the contour sampling rate
# ---------------------------------------------------------------------------

def test_d5_rise_fraction_noise_and_sampling_rate():
    for fs in (50.0, 100.0, 200.0):
        t = _t(3.0, fs)
        r = _direct(t, _triangle(t, rise=0.7))
        _close(r.rise_fraction, 0.70, 0.015, f"rise fraction at {fs:.0f} Hz")
        _close(r.slope_rise_fall_asymmetry_percent, -80.0, 6.0, f"slope asymmetry at {fs:.0f} Hz")
    t = _t(3.0)
    for sd in (2.0, 5.0, 10.0):
        values = [_direct(t, _triangle(t, rise=0.7) + _noise(t, sd, seed)).rise_fraction for seed in range(8)]
        _close(float(np.mean(values)), 0.70, 0.02, f"rise fraction with {sd} cents noise")
        values = [_direct(t, _sine(t) + _noise(t, sd, seed)).rise_fraction for seed in range(8)]
        _close(float(np.mean(values)), 0.50, 0.02, f"sinusoid rise fraction with {sd} cents noise")
    p = _program(t, _triangle(t, rise=0.7))
    _close(p.rise_fraction, 0.70, 0.015, "program path rise fraction")


# ---------------------------------------------------------------------------
# D6 - signed asymmetries
# ---------------------------------------------------------------------------

def test_d6_signed_asymmetries():
    t = _t(3.0)
    slow_rise = _direct(t, _triangle(t, rise=0.7))
    fast_rise = _direct(t, _triangle(t, rise=0.3))
    _close(slow_rise.slope_rise_fall_asymmetry_percent, -80.0, 6.0, "slow rise")
    _close(fast_rise.slope_rise_fall_asymmetry_percent, +80.0, 6.0, "fast rise")
    _close(fast_rise.rise_fraction, 0.30, 0.015, "fast-rise fraction")
    # cos + 0.2 cos 2x: crest +60, trough -40 cents -> +40 %; mirrored -> -40 %.
    up = _direct(t, _h2(t))
    down = _direct(t, -_h2(t))
    _close(up.crest_trough_asymmetry_percent, +40.0, 0.5, "crest-sharpened")
    _close(down.crest_trough_asymmetry_percent, -40.0, 0.5, "trough-sharpened")
    # Mean height above / below the mean of this waveform: 36.83 / 28.99 cents.
    _close(up.pos_neg_asymmetry_percent, +23.83, 0.3, "above/below asymmetry")
    _close(down.pos_neg_asymmetry_percent, -23.83, 0.3, "above/below asymmetry, mirrored")
    _close(up.pos_neg_balance_ratio, 36.827 / 28.986, 0.01, "balance ratio")
    _close(up.positive_excursion_mean_cents, 36.83, 0.2, "mean height above the mean")
    _close(up.negative_excursion_mean_cents, 28.99, 0.2, "mean depth below the mean")
    # The sample-based helper carries the same signs.
    tt = np.arange(0.0, 10.0 / RATE, 1e-3)
    a = vms.compute_modulation_asymmetry(_triangle(tt, rise=0.7))
    _close(a["slope_rise_fall_asymmetry_percent"], -80.0, 1.5, "helper slope asymmetry")


# ---------------------------------------------------------------------------
# D7 - noise does not look like a repeatable sinusoidal cycle
# ---------------------------------------------------------------------------

def test_d7_noise_only_is_not_good():
    t = _t(3.0)
    for seed in range(12):
        r = _direct(t, _noise(t, 20.0, seed))
        assert r.reliability_label == "low", f"seed {seed}: reliability {r.reliability_label}"
        assert r.shape_label in ("complex_or_irregular", "weak_modulation", "insufficient_data"), r.shape_label
        assert np.isnan(r.sine_template_correlation) and np.isnan(r.sine_template_nrmse)
        assert np.isnan(r.harmonic_distortion_thd) and np.isnan(r.rise_fraction)
        if np.isfinite(r.waveform_similarity_mean):
            assert r.waveform_similarity_index < 65.0, r.waveform_similarity_index
            _close(r.waveform_similarity_index, 100.0 * max(r.waveform_similarity_mean, 0.0), 1e-9, "index mapping")
    # r = 0 maps to index 0 (it was 50), r = 1 to 100.
    r = _direct(t, _sine(t))
    _close(r.waveform_similarity_index, 100.0, 0.1, "index of a perfect repetition")
    assert r.reliability_label == "good"


# ---------------------------------------------------------------------------
# D8 - labels do not call noise or rate jitter a shape
# ---------------------------------------------------------------------------

def test_d8_labels_noise_and_jitter():
    t = _t(3.0)
    wrong = ("regular_non_sinusoidal", "multicomponent_organized")
    for seed in range(8):
        r = _direct(t, _sine(t) + _noise(t, 10.0, seed))
        assert r.shape_label not in wrong, f"noise seed {seed}: {r.shape_label}"
        assert r.harmonic_distortion_thd < 0.05 or r.harmonic_distortion_thd < 2 * r.harmonic_distortion_noise_floor
    for seed in range(8):
        r = _direct(t, EXTENT * np.cos(_jittered_phase(t, 0.20, seed)))
        assert r.shape_label not in wrong, f"jitter seed {seed}: {r.shape_label}"
        if np.isfinite(r.harmonic_distortion_thd):
            assert r.harmonic_distortion_thd < 0.03, r.harmonic_distortion_thd
    # Real shapes are still recognized, also with noise.
    assert _direct(t, _h2(t)).shape_label == "regular_non_sinusoidal"
    assert _direct(t, _triangle(t, rise=0.7)).shape_label == "regular_non_sinusoidal"
    assert _direct(t, _triangle(t, rise=0.7) + _noise(t, 5.0, 1)).shape_label == "regular_non_sinusoidal"
    assert _direct(t, _sine(t)).shape_label == "sinusoidal_like"
    assert _direct(t, _sine(t) + _noise(t, 5.0, 1)).shape_label == "sinusoidal_like"
    # Sine-template correlation of cos + 0.2 cos 2x is 1 / sqrt(1.04).
    _close(_direct(t, _h2(t)).sine_template_correlation, 1 / np.sqrt(1.04), 0.003, "sine-template r with 20 % H2")
    _close(_direct(t, _h2(t)).harmonic_distortion_thd, 0.20, 0.005, "harmonic distortion with 20 % H2")


# ---------------------------------------------------------------------------
# D9 - dominant power fraction independent of zero padding
# ---------------------------------------------------------------------------

def test_d9_dominant_fraction_independent_of_zero_padding():
    t = _t(3.0)
    values = []
    for z in (1, 2, 8, 32):
        s = vms.compute_modulation_spectrum(t, _sine(t), {"zero_pad_factor": z})
        assert s["dominant_power_fraction"] == s["dominant_band_power_fraction"]
        values.append(s["dominant_power_fraction"])
    assert max(values) - min(values) < 1e-3, values
    assert min(values) > 0.99, values
    s = vms.compute_modulation_spectrum(t, _h2(t))
    _close(s["dominant_power_fraction"], 1 / 1.04, 0.003, "dominant fraction with 20 % H2")
    _close(float(s["top_component_power_fractions"][1]), 0.04 / 1.04, 0.003, "top component 2 fraction")


# ---------------------------------------------------------------------------
# D10 - entropy and bandwidth independent of rate grid and duration
# ---------------------------------------------------------------------------

def test_d10_entropy_and_bandwidth_floor():
    for seconds in (1.0, 3.0, 6.0):
        t = _t(seconds)
        for rate in (5.0, 5.25, 5.5, 6.1):
            s = vms.compute_modulation_spectrum(t, _sine(t, rate))
            assert s["modulation_spectral_entropy"] < 0.02, (seconds, rate, s["modulation_spectral_entropy"])
            assert s["modulation_spectral_bandwidth_hz"] < 0.06, (seconds, rate, s["modulation_spectral_bandwidth_hz"])
    # White noise fills the band: entropy near 1.
    t = _t(6.0)
    s = vms.compute_modulation_spectrum(t, _noise(t, 20.0, 3))
    assert s["modulation_spectral_entropy"] > 0.8, s["modulation_spectral_entropy"]
    # Two components with power 1 : 0.04 at a distance of 5.5 Hz:
    # bandwidth = 5.5 * sqrt(p (1 - p)), p = 0.04 / 1.04.
    s = vms.compute_modulation_spectrum(t, _h2(t))
    p = 0.04 / 1.04
    _close(s["modulation_spectral_bandwidth_hz"], RATE * np.sqrt(p * (1 - p)), 0.03, "bandwidth with 20 % H2")


# ---------------------------------------------------------------------------
# D11 - one phase grid for computation, export and plot
# ---------------------------------------------------------------------------

def test_d11_phase_grid():
    t = _t(3.0)
    r = _direct(t, _sine(t))
    df = vms.modulation_shape_waveforms_to_dataframe(r)
    n_points = r.cycle_waveforms.shape[1]
    one = df[df.cycle_index == 1]
    _close(float(one.normalized_phase.iloc[0]), 0.0, 1e-12, "first phase")
    _close(float(one.normalized_phase.iloc[-1]), (n_points - 1) / n_points, 1e-12, "last phase")
    # Phase 0 is the crest of the fundamental; phase 0.5 the trough.
    _close(float(one.vibrato_component_cents.iloc[0]), EXTENT, 0.3, "value at phase 0")
    _close(float(one.vibrato_component_cents.iloc[n_points // 2]), -EXTENT, 0.3, "value at phase 0.5")
    assert len(df) == r.cycle_waveforms.size
    spec = vms.modulation_shape_spectrum_to_dataframe(r)
    _close(float(spec.power_db_re_peak.max()), 0.0, 1e-9, "spectrum peak level")


# ---------------------------------------------------------------------------
# D12 - same columns whether the analysis ran or not
# ---------------------------------------------------------------------------

def test_d12_empty_dictionary_has_the_same_keys():
    t = _t(3.0)
    real = vms.modulation_shape_result_to_dict(_direct(t, _sine(t)))
    empty = vms.modulation_shape_empty_dict()
    assert list(real.keys()) == list(empty.keys())
    for key in ("ModShape_DominantBinPowerFraction", "ModShape_PositiveNegativeAsymmetry_%",
                "ModShape_WaveformSimilarity"):
        assert key in real, key
    assert empty["ModShape_ShapeLabel"] == "not_run" and empty["ModShape_ReliabilityLabel"] == "not_available"
    for key, value in empty.items():
        if isinstance(value, float):
            assert np.isnan(value), f"{key} = {value} in the empty row"
    assert empty["ModShape_ShapeCyclesUsed"] == 0


# ---------------------------------------------------------------------------
# Values that were correct before must stay correct; missing input -> NaN
# ---------------------------------------------------------------------------

def test_values_found_correct_are_unchanged():
    t = _t(3.0)
    for rate in (4.1, 5.5, 7.7):
        s = vms.compute_modulation_spectrum(t, _sine(t, rate))
        _close(s["dominant_mod_freq_hz"], rate, 0.005, f"dominant frequency {rate}")
    p = _program(t, _sine(t))
    _close(p.dominant_mod_freq_hz, RATE, 0.005, "program dominant frequency")
    assert p.sine_template_correlation > 0.9999 and p.sine_template_nrmse < 0.01
    assert p.waveform_similarity_mean > 0.995
    assert p.shape_label == "sinusoidal_like" and p.reliability_label == "good"
    _close(p.fundamental_amplitude_cents, EXTENT, 0.5, "fundamental amplitude")
    _close(p.modulation_half_range_cents, EXTENT * np.sin(0.45 * np.pi), 0.5, "5-95 % half-range")
    # Time normalisation of the cycles: 20 % rate jitter does not distort the shape.
    j = _direct(t, EXTENT * np.cos(_jittered_phase(t, 0.20, 0)))
    assert j.sine_template_correlation > 0.999, j.sine_template_correlation
    # Fast sinusoids (7 samples per cycle at 14 Hz).
    for rate in (8.0, 12.0, 14.0):
        t5 = _t(5.0)
        f = _program(t5, 2 * _sine(t5, rate))
        assert f.shape_label == "sinusoidal_like", (rate, f.shape_label)
        assert f.sine_template_nrmse < 0.01, (rate, f.sine_template_nrmse)


def test_missing_input_gives_nan():
    t = _t(3.0)
    for x in (np.full(t.size, np.nan), np.zeros(t.size)):
        r = vms.analyze_vibrato_modulation_shape(t, x)
        assert r.shape_label == "insufficient_data" and r.reliability_label == "low"
        d = vms.modulation_shape_result_to_dict(r)
        for key, value in d.items():
            if isinstance(value, float) and "uration" not in key:
                assert np.isnan(value), f"{key} = {value} without data"
        assert d["ModShape_ShapeCyclesUsed"] == 0
    # Fewer than five contour samples per cycle: no cycle shape, NaN (not 0).
    fs = 50.0
    t = _t(4.0, fs)
    r = _direct(t, _sine(t, 12.0))
    assert r.n_shape_cycles == 0 and r.shape_label == "insufficient_data"
    assert np.isnan(r.harmonic2_amplitude_ratio) and np.isnan(r.harmonic_distortion_thd)
    assert np.isnan(r.crest_trough_asymmetry_percent) and np.isnan(r.rise_fraction)
    _close(r.dominant_mod_freq_hz, 12.0, 0.01, "dominant frequency at 50 Hz")
    # Only harmonics 1-2 fit below 0.45 fs: the third harmonic is NaN, not 0.
    r = _direct(t, _sine(t, 10.0))
    assert r.harmonics_used == 2, r.harmonics_used
    assert np.isnan(r.harmonic3_amplitude_ratio)
    assert r.harmonic2_amplitude_ratio < 0.02, r.harmonic2_amplitude_ratio


# ---------------------------------------------------------------------------
# vibrato_complexity.py (figure module, not called by the program)
# ---------------------------------------------------------------------------

def test_complexity_panel_fixes():
    import matplotlib.pyplot as plt
    import vibrato_complexity as vc

    # C2: axis limits follow the data.
    rng = np.random.default_rng(0)
    rates = 5.5 + 0.1 * rng.standard_normal(15)
    extents = 50.0 + 2.0 * rng.standard_normal(15)
    fig, ax = plt.subplots()
    vc._panel_rate_extent_scatter(ax, SimpleNamespace(cycle_rates_hz=rates, cycle_extents_cents=extents))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 > 4.5 and y0 > 40.0, (x0, y0)
    assert (rates.max() - rates.min()) / (x1 - x0) > 0.6
    plt.close(fig)

    # C3: the stacked segments add up to the index with renormalized weights.
    fig, ax = plt.subplots()
    dyn = SimpleNamespace(stability_index=100.0 * (0.75 * 40 + 0.8 * 25) / 65.0, stable_cv_rate_percent=5.0,
                          stable_cv_extent_percent=np.nan, fragmentation_index=20.0)
    vc._panel_stability_decomposition(ax, dyn, None, None)
    segments = []
    for text in ax.texts:
        try:
            segments.append(float(text.get_text()))
        except ValueError:
            pass
    _close(sum(segments), dyn.stability_index, 0.11, "sum of stability segments")
    plt.close(fig)

    # C4: a missing radar value is not drawn at the centre.
    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    dyn = SimpleNamespace(stable_cv_rate_percent=3.0, stable_cv_extent_percent=8.0)
    reg = SimpleNamespace(determinism=0.97, line_length=9.0, sample_entropy=float("inf"),
                          jitter_local_percent=2.0, shimmer_local_percent=5.0)
    vc._panel_radar(ax, dyn, reg, None)
    radii = np.asarray(ax.lines[0].get_ydata(), dtype=float)
    assert np.isnan(radii[2]), radii
    assert np.all(np.isfinite(np.delete(radii, 2)))
    plt.close(fig)


def main():
    tests = [
        test_d1_no_second_component_for_pure_sinusoid,
        test_d2_rolling_window_in_periods,
        test_d3_second_harmonic_recovered_at_all_rates,
        test_d4_edge_transient_excluded,
        test_d5_rise_fraction_noise_and_sampling_rate,
        test_d6_signed_asymmetries,
        test_d7_noise_only_is_not_good,
        test_d8_labels_noise_and_jitter,
        test_d9_dominant_fraction_independent_of_zero_padding,
        test_d10_entropy_and_bandwidth_floor,
        test_d11_phase_grid,
        test_d12_empty_dictionary_has_the_same_keys,
        test_values_found_correct_are_unchanged,
        test_missing_input_gives_nan,
        test_complexity_panel_fixes,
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
        print(f"{failed} of {len(tests)} modulation-shape audit checks FAILED.")
        sys.exit(1)
    print(f"All {len(tests)} modulation-shape audit checks passed.")


if __name__ == "__main__":
    main()
