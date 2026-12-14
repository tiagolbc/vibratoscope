"""Regression checks for the VibratoScope 2.2.0 corrections of Core FM.

Author: Tiago Lima Bicalho Cruz

Files under test: vibrato_integrated_regularity.py (desktop Core FM) and
web_corefm.py (cycle-based index CoreFM_Web099).  One check per defect of the
2.2.0 audit (D1-D12), followed by checks of what the audit found correct.
Test signals are synthetic F0 contours of known rate, half-extent and
irregularity at 220 Hz and 200 frames/s (Praat step 0.005 s).  Run from the
package root with:
    python tests/audit_2_2_corefm.py
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import core  # noqa: E402
import filters  # noqa: E402
import utils  # noqa: E402
import regularity as rg  # noqa: E402
import vibrato_dynamics as vd  # noqa: E402
import vibrato_integrated_regularity as vir  # noqa: E402
import web_corefm as wc  # noqa: E402
from cycle_model import full_cycle_measurements, half_cycles_from_params  # noqa: E402

FS = 200.0
SEEDS = 6

# The calls of gui_pyside6_fixed._compute_regularity_and_dynamics.
REG_KW = dict(resample_method="linear", resample_fs=100.0, lowpass_cutoff_hz=20.0, lowpass_order=4,
              min_rate_hz=2.0, max_rate_hz=15.0, peak_prominence_cents=12.0, min_extent_cents=12.0,
              sampen_m=3, sampen_r=0.1, sampen_distance="chebyshev", embedding_dimension=3,
              embedding_delay=4, target_recurrence_rate=0.05, epsilon_step=0.05, lmin=2)
DYN_OPTS = {"resample_fs": 100.0, "resample_method": "linear", "reference_window_s": 0.45,
            "bandpass_low_hz": 2.0, "bandpass_high_hz": 15.0, "bandpass_order": 4,
            "emergence_ratio": 0.20, "stable_extent_tolerance_ratio": 0.25,
            "stable_rate_tolerance_ratio": 0.15, "min_stable_duration_s": 0.25,
            "compute_amplitude_coupling": False, "feedback_style": "pedagogical"}
INT_OPTS = {"rolling_window_s": 0.50, "rolling_step_s": 0.10, "rolling_min_valid_fraction": 0.50}


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def synth(dur=3.0, rate=5.5, ext=50.0, jitter=0.0, drift_hz=0.0, ext_cyc_sd=0.0, noise=0.0,
          h2=0.0, start_deg=0.0, slips=(), seed=0, fs=FS):
    """times, F0 (Hz).  jitter and ext_cyc_sd: relative SD of the rate and of
    the half-extent of each cycle.  slips: (time_s, degrees) phase jumps."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur, 1.0 / fs)
    n_cycles = int(dur * (rate + abs(drift_hz)) * 2) + 10
    rates = np.clip(rate * (1.0 + jitter * rng.standard_normal(n_cycles)), 0.3 * rate, 3 * rate)
    scale = np.clip(1.0 + ext_cyc_sd * rng.standard_normal(n_cycles), 0.1, 3.0)
    phase = np.empty(t.size)
    ph = 0.0
    for i, ti in enumerate(t):
        phase[i] = ph
        ph += (rates[int(np.floor(ph))] + drift_hz * (ti / dur - 0.5)) / fs
    cyc = np.floor(phase).astype(int)
    angle = 2 * np.pi * phase + np.radians(start_deg)
    for when, degrees in slips:
        angle = angle + np.radians(degrees) * (t >= when)
    w = np.sin(angle) + h2 * np.cos(2 * angle)
    cents = ext * scale[cyc] * w + noise * rng.standard_normal(t.size)
    return t, 220.0 * 2.0 ** (cents / 1200.0)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _regions_of(t, regions):
    return regions or [(float(t[0]), float(t[-1]))]


def desktop(t, f0, regions=None, with_regularity=True, int_opts=None, audio=None, sr=None):
    """Core FM 2.2: one regularity and one dynamics run per region."""
    dyns, regs = [], []
    for a, b in _regions_of(t, regions):
        m = (t >= a) & (t <= b)
        tr, fr = t[m], f0[m]
        reg = None
        if with_regularity:
            try:
                reg = _quiet(rg.analyze_vibrato_regularity, tr, fr, **REG_KW)
            except Exception:
                reg = None
        opts = dict(DYN_OPTS)
        y = None
        if audio is not None:
            opts["compute_amplitude_coupling"] = True
            y = audio[int(round(tr[0] * sr)):int(round(tr[-1] * sr)) + 1]
            tr = tr - tr[0]
        dyns.append(_quiet(vd.analyze_vibrato_dynamics, tr, fr, audio_signal=y, sr=sr, options=opts))
        regs.append(reg)
    integ = _quiet(vir.analyze_integrated_vibrato_regularity, dyns, regs, options=int_opts or INT_OPTS)
    return integ, dyns, regs


def cycles_of(t, f0):
    """Complete-cycle windows as the GUI builds them (100 Hz contour, 3-9 Hz detection)."""
    cents = 1200.0 * np.log2(f0)
    cents = cents - np.nanmedian(cents)
    tu, cu = utils.resample_to_uniform_time(t, cents, new_sr=100, method="linear")
    filt = filters.preprocess_vibrato_contour(cu, fs=100, lowcut=3.0, highcut=9.0, order=4,
                                              median_kernel_size=0, preserve_nans=True)
    out = _quiet(core.detect_vibrato_cycles, tu, cu, filt, prominence=5.0, distance=5, smoothing_window=3,
                 extent_mode="hoe", extent_source="raw", rhe_window_size=5, extremum_model="shape_adaptive")
    _, _, _, ext, tv, rv, idx = out
    params = core.compute_cycle_parameters(tv, rv, ext, idx, extent_mode="hoe", rhe_window_size=5)
    params = core.filter_vibrato_cycles(params, min_half_extent=10.0, max_half_extent=300.0,
                                        min_rate_hz=2.0, max_rate_hz=15.0)
    params, _ = core.exclude_edge_half_cycles(params, tu, cu, guard_periods=1.0)
    return full_cycle_measurements(half_cycles_from_params(params), tu, cu)


def web(t, f0, regions=None):
    return wc.compute_web_corefm(cycles_of(t, f0), t, f0, _regions_of(t, regions))


def _check(value, lo, hi, label):
    if not (np.isfinite(value) and lo <= value <= hi):
        raise AssertionError(f"{label}: got {value}, expected within [{lo}, {hi}]")


def _mean_over_seeds(fn, **kw):
    return float(np.nanmean([fn(*synth(seed=s, **kw)) for s in range(SEEDS)]))


# ---------------------------------------------------------------------------
# D1-D12
# ---------------------------------------------------------------------------

def test_d1_perfect_sinusoid_any_length_and_start_phase():
    """D1: no edge transients; a perfect sinusoid scores the same whatever its
    length (1.5-12 s) and wherever the excerpt cuts the cycle."""
    d_vals, w_vals = [], []
    for dur in (1.5, 3.0, 6.0, 12.0):
        t, f0 = synth(dur=dur)
        d_vals.append(desktop(t, f0)[0].core_fm_regularity_index)
        w_vals.append(web(t, f0)["CoreFM_Web099"])
    for deg in range(0, 360, 45):
        t, f0 = synth(start_deg=deg)
        integ = desktop(t, f0)[0]
        d_vals.append(integ.core_fm_regularity_index)
        w_vals.append(web(t, f0)["CoreFM_Web099"])
        _check(integ.rolling_consistency_component, 99.0, 100.0, f"rolling consistency, start {deg} deg")
        _check(float(np.nanmax(integ.rolling_instability_index)), 0.0, 2.0, "largest window instability")
    _check(min(d_vals), 99.0, 100.0, "desktop Core FM, perfect sinusoid (lowest)")
    _check(max(d_vals) - min(d_vals), 0.0, 1.0, "desktop Core FM range over length and start phase")
    _check(min(w_vals), 99.0, 100.0, "web Core FM, perfect sinusoid (lowest)")
    _check(max(w_vals) - min(w_vals), 0.0, 1.0, "web Core FM range over length and start phase")
    # 1 s: fewer cycles than the nonlinear index needs; no value, and the
    # three-component index agrees with the longer excerpts.
    integ = desktop(*synth(dur=1.0))[0]
    assert not np.isfinite(integ.core_fm_regularity_index) and "nonlinear" in integ.core_fm_note
    _check(integ.core_fm_three_component_index, 99.0, 100.0, "three-component index at 1 s")


def test_d2_desktop_phase_component_follows_slips():
    """D2: the phase component falls with the number of phase slips and stays
    at 100 for wobble, noise, jitter and a fixed asymmetric shape."""
    values, counts = [], []
    for n_slips in (0, 1, 3):
        slips = [(3.0 * (k + 1) / (n_slips + 1), 180.0) for k in range(n_slips)]
        integ = desktop(*synth(slips=slips))[0]
        values.append(integ.phase_continuity_component)
        counts.append(integ.phase_slip_count)
    assert counts == [0, 1, 3], counts
    _check(values[0], 99.5, 100.0, "phase component, no slip")
    _check(values[1], 80.0, 95.0, "phase component, one slip of 180 degrees")
    _check(values[2], 40.0, values[1] - 10.0, "phase component, three slips")
    t = np.arange(0.0, 3.0, 1.0 / FS)
    wobble = 220.0 * 2.0 ** ((50 * np.sin(2 * np.pi * 5.5 * t) + 30 * np.sin(2 * np.pi * t + 0.7)) / 1200.0)
    _check(desktop(t, wobble)[0].phase_continuity_component, 99.0, 100.0, "phase component, 30-cent 1 Hz wobble")
    for kw in (dict(noise=10.0), dict(jitter=0.10), dict(h2=0.3)):
        m = _mean_over_seeds(lambda tt, ff: desktop(tt, ff)[0].phase_continuity_component, **kw)
        _check(m, 98.0, 100.0, f"phase component, {kw}")


def test_d3_web_phase_component():
    """D3: the web phase component is built on the vibrato-band component: it
    ignores wobble, noise and jitter and falls with phase slips."""
    key = "CoreFM_Web099_PhaseContinuity"
    t = np.arange(0.0, 3.0, 1.0 / FS)
    for cents, hz in ((30, 1.0), (50, 1.0), (30, 2.0)):
        f0 = 220.0 * 2.0 ** ((50 * np.sin(2 * np.pi * 5.5 * t) + cents * np.sin(2 * np.pi * hz * t + 0.7)) / 1200.0)
        _check(web(t, f0)[key], 99.0, 100.0, f"web phase, {cents}-cent wobble at {hz} Hz")
    for kw in (dict(noise=10.0), dict(noise=20.0), dict(jitter=0.10), dict(jitter=0.20), dict(h2=0.3)):
        _check(_mean_over_seeds(lambda tt, ff: web(tt, ff)[key], **kw), 97.0, 100.0, f"web phase, {kw}")
    one = web(*synth(slips=[(1.5, 180.0)]))
    three = web(*synth(slips=[(0.75, 180.0), (1.5, 180.0), (2.25, 180.0)]))
    assert one["CoreFM_Web099_PhaseSlipCount"] == 1, one["CoreFM_Web099_PhaseSlipCount"]
    _check(one[key], 80.0, 95.0, "web phase, one slip")
    _check(three[key], 30.0, one[key] - 10.0, "web phase, three slips")
    quarter = web(*synth(dur=4.0, slips=[(2.03, 90.0)]))
    assert quarter["CoreFM_Web099_PhaseSlipCount"] == 1, "a quarter-cycle slip is detected"


def test_d4_regions_scored_separately():
    """D4: a perfect sinusoid cut in 1, 2 or 3 regions scores the same; the
    combination is the duration-weighted mean of the regions."""
    t, f0 = synth(dur=7.0)
    cuts = ([(0.5, 6.5)], [(0.5, 3.4), (3.49, 6.5)], [(0.5, 2.4), (2.49, 4.4), (4.49, 6.5)])
    d = [desktop(t, f0, r)[0].core_fm_regularity_index for r in cuts]
    w = [web(t, f0, r)["CoreFM_Web099"] for r in cuts]
    _check(min(d), 99.0, 100.0, "desktop Core FM in regions (lowest)")
    _check(max(d) - min(d), 0.0, 1.0, "desktop Core FM range over 1, 2, 3 regions")
    _check(min(w), 99.0, 100.0, "web Core FM in regions (lowest)")
    _check(max(w) - min(w), 0.0, 1.0, "web Core FM range over 1, 2, 3 regions")
    # A regular and an irregular region: weighted mean of the two.
    t1, f1 = synth(dur=2.0)
    t2, f2 = synth(dur=4.0, jitter=0.15, seed=3)
    t = np.concatenate([t1, t2 + 3.0])
    f0 = np.concatenate([f1, f2])
    a = desktop(t, f0, [(0.0, 1.995)])[0].core_fm_regularity_index
    b = desktop(t, f0, [(3.0, 6.995)])[0].core_fm_regularity_index
    both = desktop(t, f0, [(0.0, 1.995), (3.0, 6.995)])[0]
    expected = (a * 1.995 + b * 3.995) / (1.995 + 3.995)
    _check(both.core_fm_regularity_index, expected - 0.05, expected + 0.05, "duration-weighted Core FM")
    assert both.regions_scored == 2 and both.regions_total == 2
    # A region without vibrato is left out and named.
    t3 = np.concatenate([t1, np.arange(0.0, 2.0, 1.0 / FS) + 3.0])
    f3 = np.concatenate([f1, np.full(int(2.0 * FS), 220.0)])
    mixed = desktop(t3, f3, [(0.0, 1.995), (3.0, 4.995)])[0]
    _check(mixed.core_fm_regularity_index, a - 0.05, a + 0.05, "Core FM with one region without vibrato")
    assert mixed.regions_scored == 1 and any("Region 2 not included" in n for n in mixed.notes)


def test_d5_no_vibrato_and_missing_components():
    """D5: no vibrato gives NaN and its own label; a missing component gives
    NaN and a note, never a reweighted sum."""
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 3.0, 1.0 / FS)
    cases = {"straight tone + 3 c noise": 3 * rng.standard_normal(t.size),
             "linear glide of 300 c": 300 * t / 3.0,
             "random walk": np.cumsum(0.3 * rng.standard_normal(t.size))}
    for name, cents in cases.items():
        f0 = 220.0 * 2.0 ** (cents / 1200.0)
        integ = desktop(t, f0)[0]
        assert not np.isfinite(integ.core_fm_regularity_index), name
        assert integ.core_fm_label == "no_vibrato_detected", (name, integ.core_fm_label)
        assert not np.isfinite(integ.core_fm_three_component_index), name
        for comp in (integ.dynamic_stability_component, integ.phase_continuity_component,
                     integ.rolling_consistency_component, integ.extended_vibrato_organization_index):
            assert not np.isfinite(comp), name
        res = web(t, f0)
        assert not np.isfinite(res["CoreFM_Web099"]) and res["CoreFM_Web099_Label"] == "no vibrato detected", name
    # No regularity result: no Core FM, the three-component index says so.
    integ = desktop(*synth(noise=20.0, seed=1), with_regularity=False)[0]
    assert not np.isfinite(integ.core_fm_regularity_index) and integ.core_fm_label == "not_available"
    assert "nonlinear regularity" in integ.core_fm_note
    _check(integ.core_fm_three_component_index, 50.0, 100.0, "three-component index")
    # Only one component present: not 100.
    stub = SimpleNamespace(definitions_version="2.2.0", vibrato_detected=True, times_uniform=np.arange(0, 3, 0.01),
                           phase_continuity_index=100.0, phase_slip_fraction=0.0)
    integ = _quiet(vir.analyze_integrated_vibrato_regularity, stub, None, INT_OPTS)
    assert not np.isfinite(integ.core_fm_regularity_index) and not np.isfinite(integ.core_fm_three_component_index)
    # Web: fewer than four cycles, and a missing component.
    res = web(*synth(dur=0.8))
    assert not np.isfinite(res["CoreFM_Web099"]) and res["CoreFM_Web099_Label"] == "not available"
    assert res["CoreFM_Web099_Note"]
    assert not np.isfinite(wc.strict_weighted_mean([90.0, np.nan, 80.0], [0.5, 0.25, 0.25]))


def test_d6_dynamic_stability_monotonic():
    """D6: dynamic stability falls monotonically with rate jitter, extent
    variability and noise, up to the extremes."""
    sweeps = {"jitter": (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50),
              "ext_cyc_sd": (0.0, 0.10, 0.20, 0.40, 0.60, 0.80),
              "noise": (0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0)}
    for key, levels in sweeps.items():
        dyn = [_mean_over_seeds(lambda tt, ff: desktop(tt, ff)[0].dynamic_stability_component, **{key: v})
               for v in levels]
        steps = np.diff(dyn)
        assert np.all(steps < 0.0), f"dynamic stability not monotonic with {key}: {np.round(dyn, 1)}"
        _check(dyn[0], 99.0, 100.0, f"dynamic stability, {key} = 0")
        _check(dyn[-1], 0.0, 60.0, f"dynamic stability, largest {key}")


def test_d7_amfm_needs_measurable_am_and_is_not_in_the_index():
    """D7: without measurable AM no PLV is reported; with AM it is reported;
    neither changes Core FM or the Extended index."""
    sr = 22050
    ta = np.arange(int(3 * sr)) / sr
    fa = 220.0 * 2.0 ** (50 * np.sin(2 * np.pi * 5.5 * ta) / 1200.0)
    carrier = 0.3 * np.sin(2 * np.pi * np.cumsum(fa) / sr)
    t, f0 = synth()
    silent = desktop(t, f0)[0]
    flat = desktop(t, f0, audio=carrier, sr=sr)[0]
    am = desktop(t, f0, audio=carrier * (1 + 0.15 * np.sin(2 * np.pi * 5.5 * (ta - 0.02))), sr=sr)[0]
    assert not flat.am_measurable and not np.isfinite(flat.amfm_phase_locking_value)
    assert flat.amfm_phase_stability_label == "no_measurable_am"
    assert not np.isfinite(flat.amfm_phase_locking_component)
    _check(flat.am_component_sd_db, 0.0, 0.05, "AM SD of a constant-amplitude tone (dB)")
    assert am.am_measurable
    _check(am.amfm_phase_locking_value, 0.95, 1.0, "PLV with 15 % AM")
    for other in (flat, am):
        _check(other.core_fm_regularity_index, silent.core_fm_regularity_index - 0.05,
               silent.core_fm_regularity_index + 0.05, "Core FM with and without audio")
        assert other.extended_vibrato_organization_index == other.core_fm_regularity_index
        assert other.integrated_regularity_index == other.core_fm_regularity_index


def test_d8_web_perturbation_between_whole_cycles():
    """D8: local perturbation between consecutive cycles of one anchor."""
    ratios = []
    for seed in range(SEEDS):
        full = cycles_of(*synth(dur=6.0, jitter=0.05, seed=seed))
        rates = [c["rate_hz"] for c in full]
        overlapping = wc.local_perturbation_percent(rates)
        same = wc.same_anchor_perturbation_percent(full, "rate_hz")
        by_hand = np.mean([wc.local_perturbation_percent([c["rate_hz"] for c in full if c["anchor_kind"] == a])
                           for a in ("peak", "trough")])
        _check(same, by_hand - 1e-9, by_hand + 1e-9, "same-anchor perturbation")
        ratios.append(same / overlapping)
    _check(float(np.mean(ratios)), 1.4, 2.2, "same-anchor / overlapping perturbation")


def test_d9_no_fallback_phase_path():
    """D9: slips are counted as events by one detector; the count does not
    change with the frame rate and is not replaced by another estimate."""
    counts = []
    for fs in (100.0, 200.0):
        integ = desktop(*synth(dur=4.0, slips=[(2.03, 180.0)], fs=fs))[0]
        counts.append(integ.phase_slip_count)
    assert counts == [1, 1], counts
    integ, dyns, regs = desktop(*synth())
    fields = {k: getattr(dyns[0], k) for k in dyns[0].__dataclass_fields__}
    fields["initial_polarity"] = "not_available"
    other = _quiet(vir.analyze_integrated_vibrato_regularity, SimpleNamespace(**fields), regs[0], INT_OPTS)
    assert other.phase_slip_count == 0 and other.phase_slip_fraction == integ.phase_slip_fraction
    assert other.phase_continuity_component == integ.phase_continuity_component
    # Without slip data there is no phase component and no index.
    fields["phase_slip_fraction"] = np.nan
    fields["phase_continuity_index"] = np.nan
    none = _quiet(vir.analyze_integrated_vibrato_regularity, SimpleNamespace(**fields), regs[0], INT_OPTS)
    assert not np.isfinite(none.phase_continuity_component) and not np.isfinite(none.core_fm_regularity_index)


def test_d10_rolling_excursion_one_definition():
    """D10: upper and lower excursion are means of extrema or NaN."""
    for rate in (2.2, 2.5, 3.0, 5.5):
        t = np.arange(0.0, 4.0, 0.01)
        out = vir.compute_rolling_upper_lower_excursion(t, 50 * np.sin(2 * np.pi * rate * t),
                                                        require_both_extrema=True)
        asym = out["asymmetry_percent"]
        finite = asym[np.isfinite(asym)]
        if finite.size:
            _check(float(np.max(np.abs(finite))), 0.0, 1.0, f"asymmetry of a symmetric sinusoid at {rate} Hz")
            upper = out["upper_mean_cents"][np.isfinite(asym)]
            _check(float(np.min(upper)), 49.0, 50.01, f"upper excursion at {rate} Hz")
    integ = desktop(*synth(rate=5.5))[0]
    _check(float(np.nanmax(np.abs(integ.excursion_asymmetry_series_percent))), 0.0, 1.0, "rolling asymmetry in the layer")


def test_d11_no_cap_index_is_continuous():
    """D11: the index has no cap; a small change of an input is a small change."""
    integ, dyns, regs = desktop(*synth(jitter=0.2, seed=2))
    assert integ.core_fm_regularity_index == integ.core_fm_uncapped_index
    assert integ.core_fm_score_adjustment_note == "" and integ.integrated_score_adjustment_note == ""
    fields = {k: getattr(dyns[0], k) for k in dyns[0].__dataclass_fields__}
    values = []
    for frag, stab, kind in ((79.9, 55.1, "cropped_steady_excerpt"), (80.1, 54.9, "fragmented_excerpt")):
        fields.update(fragmentation_index=frag, stability_index=stab, excerpt_kind=kind)
        values.append(_quiet(vir.analyze_integrated_vibrato_regularity, SimpleNamespace(**fields), regs[0],
                             INT_OPTS).core_fm_regularity_index)
    _check(abs(values[0] - values[1]), 0.0, 0.05, "change of Core FM across the former cap thresholds")


def test_d12_rolling_consistency_independent_of_step():
    """D12: rolling consistency does not depend on the step between windows."""
    for kw in (dict(dur=4.0, drift_hz=3.0), dict(dur=4.0, jitter=0.08, seed=3)):
        t, f0 = synth(**kw)
        vals = [desktop(t, f0, int_opts=dict(INT_OPTS, rolling_step_s=s))[0].rolling_consistency_component
                for s in (0.02, 0.05, 0.10, 0.25)]
        _check(max(vals) - min(vals), 0.0, 0.5, f"rolling consistency range over steps, {kw}")


# ---------------------------------------------------------------------------
# Structure, labels, published definition
# ---------------------------------------------------------------------------

def test_one_set_of_labels():
    """Desktop and web labels use the same thresholds (85, 70, 55, 40)."""
    norm = lambda s: s.replace("_", " ").replace("-", " ")
    for v in (100.0, 85.0, 84.99, 70.0, 69.99, 55.0, 54.99, 40.0, 39.99, 0.0, np.nan):
        assert norm(vir.label_core_fm(v)) == norm(wc.label_core_fm(v)), v
    assert vir.label_core_fm(84.99) == "moderately_high_regularity" and vir.label_core_fm(39.99) == "low_regularity"
    assert norm(vir.label_core_fm(90.0, False)) == norm(wc.label_core_fm(90.0, False)) == "no vibrato detected"


def test_extended_index_and_descriptors():
    """The Extended index equals Core FM and does not move with excursion
    asymmetry; duplicates are named in the notes."""
    integ, dyns, regs = desktop(*synth(h2=0.3))
    _check(abs(integ.excursion_asymmetry_percent), 15.0, 40.0, "asymmetry of sin + 0.3 cos2 (%)")
    assert integ.extended_vibrato_organization_index == integ.core_fm_regularity_index
    fields = {k: getattr(dyns[0], k) for k in dyns[0].__dataclass_fields__}
    fields["excursion_asymmetry_percent"] = 0.0
    flat = _quiet(vir.analyze_integrated_vibrato_regularity, SimpleNamespace(**fields), regs[0], INT_OPTS)
    assert flat.core_fm_regularity_index == integ.core_fm_regularity_index
    row = vir.integrated_regularity_result_to_dict(integ)
    assert row["Integrated_DefinitionsVersion"] == "2.2.0"
    assert "Identical values under several keys" in row["Integrated_Notes"]
    assert "convention" in row["Integrated_Notes"]
    assert row["Integrated_RegularityIndex"] == row["Integrated_CoreFMRegularityIndex"]


def test_published_2_0_3_definition_unchanged():
    """A dynamics result of the 2.0.3 options is scored by the unchanged code:
    reweighting, cap and labels of 2.0.3 are still there."""
    t, f0 = synth()
    opts = dict(DYN_OPTS)
    opts.update(vd.DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS)
    dyn = _quiet(vd.analyze_vibrato_dynamics, t, f0, options=opts)
    assert not str(getattr(dyn, "definitions_version", "2.1")).startswith("2.2")
    integ = _quiet(vir.analyze_integrated_vibrato_regularity, dyn, None, INT_OPTS)
    assert integ.definitions_version == "2.1"
    assert integ.core_fm_label.endswith("_integrated_regularity")
    # 2.0.3 reweights the three remaining components: 0.25, 0.10, 0.45 over 0.80.
    expected = (0.25 * integ.dynamic_stability_component + 0.10 * integ.phase_continuity_component
                + 0.45 * integ.rolling_consistency_component) / 0.80
    _check(integ.core_fm_uncapped_index, expected - 1e-9, expected + 1e-9, "2.0.3 Core FM (reweighted)")
    stub = SimpleNamespace(times_uniform=dyn.times_uniform, dynamic_rate_hz=dyn.dynamic_rate_hz,
                           dynamic_extent_cents=dyn.dynamic_extent_cents, stable_mask=dyn.stable_mask,
                           vibrato_component_cents=dyn.vibrato_component_cents, phase_continuity_index=99.9,
                           initial_polarity="upward", vibrato_phase_rad=dyn.vibrato_phase_rad,
                           stability_index=54.9, fragmentation_index=80.0, excerpt_kind="cropped_steady_excerpt")
    capped = _quiet(vir.analyze_integrated_vibrato_regularity, stub, None, INT_OPTS)
    _check(capped.core_fm_regularity_index, 69.9, 69.9, "2.0.3 cap")


def test_web_sample_entropy_and_neighbouring_note():
    """SampEn without a match is NaN; a region is filtered on its own, so a
    note 700 cents away before it does not change the result."""
    # Templates of length 2 match six times, never with the next sample:
    # the entropy is not defined (2.1.x returned log(6) = 1.79).
    series = np.array([0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4], dtype=float)
    assert np.isnan(wc.sample_entropy_delay(series, 2, 0.2, 1))
    assert wc.sample_entropy_delay(np.ones(50)) == 0.0
    t, f0 = synth()
    alone = web(t, f0)
    lead = np.arange(0.0, 4.0, 1.0 / FS)
    t2 = np.concatenate([lead, t + 4.0])
    f2 = np.concatenate([np.full(lead.size, 220.0 * 2.0 ** (-700.0 / 1200.0)), f0])
    shifted = [dict(c, start_time_s=c["start_time_s"] + 4.0, end_time_s=c["end_time_s"] + 4.0,
                    center_time_s=c["center_time_s"] + 4.0) for c in cycles_of(t, f0)]
    after = wc.compute_web_corefm(shifted, t2, f2, [(4.0, float(t2[-1]))])
    _check(after["CoreFM_Web099_SampEn_Excess"], 0.0, 0.005, "SampEn excess after a note 700 cents lower")
    _check(abs(after["CoreFM_Web099"] - alone["CoreFM_Web099"]), 0.0, 0.3, "web Core FM, alone and after another note")


# ---------------------------------------------------------------------------
# What the audit found correct stays correct
# ---------------------------------------------------------------------------

def test_found_correct_stays_correct():
    """Drift slopes, invariance to extent, rate and frame rate, monotonic
    index, isolation of the phase component, fixed asymmetric shape."""
    integ = desktop(*synth(dur=4.0, drift_hz=2.0))[0]
    _check(integ.rolling_rate_drift_hz_per_s, 0.48, 0.52, "rate drift (true 0.50 Hz/s)")
    t = np.arange(0.0, 4.0, 1.0 / FS)
    grow = 220.0 * 2.0 ** (50 * (1 + 0.4 * (t / 4 - 0.5)) * np.sin(2 * np.pi * 5.5 * t) / 1200.0)
    _check(desktop(t, grow)[0].rolling_extent_drift_cents_per_s, 4.8, 5.2, "extent drift (true 5.0 cents/s)")
    for kw in (dict(ext=20.0), dict(ext=100.0), dict(rate=4.5), dict(rate=6.5)):
        tt, ff = synth(**kw)
        _check(desktop(tt, ff)[0].core_fm_regularity_index, 99.0, 100.0, f"desktop Core FM, {kw}")
        _check(web(tt, ff)["CoreFM_Web099"], 99.0, 100.0, f"web Core FM, {kw}")
    # Frame rate: the same contour at 100 and 200 frames/s.
    tt, ff = synth(jitter=0.08, seed=2, fs=600.0)
    d = [desktop(tt[::k], ff[::k])[0].core_fm_regularity_index for k in (6, 3)]
    w = [web(tt[::k], ff[::k])["CoreFM_Web099"] for k in (6, 3)]
    _check(abs(d[0] - d[1]), 0.0, 0.3, "desktop Core FM at 100 and 200 frames/s")
    _check(abs(w[0] - w[1]), 0.0, 0.5, "web Core FM at 100 and 200 frames/s")
    # Monotonic index.
    for key, levels in (("jitter", (0.0, 0.02, 0.05, 0.10, 0.20)), ("ext_cyc_sd", (0.0, 0.05, 0.10, 0.20, 0.40)),
                        ("noise", (0.0, 2.0, 5.0, 10.0, 20.0))):
        dd = [_mean_over_seeds(lambda a, b: desktop(a, b)[0].core_fm_regularity_index, **{key: v}) for v in levels]
        ww = [_mean_over_seeds(lambda a, b: web(a, b)["CoreFM_Web099"], **{key: v}) for v in levels]
        assert np.all(np.diff(dd) < 0), f"desktop Core FM not monotonic with {key}: {np.round(dd, 1)}"
        assert np.all(np.diff(ww) < 0), f"web Core FM not monotonic with {key}: {np.round(ww, 1)}"
    # Isolation: extent variability and rate drift leave the phase component alone.
    for kw in (dict(ext_cyc_sd=0.2, seed=1), dict(drift_hz=3.0)):
        tt, ff = synth(**kw)
        _check(desktop(tt, ff)[0].phase_continuity_component, 99.0, 100.0, f"desktop phase component, {kw}")
        _check(web(tt, ff)["CoreFM_Web099_PhaseContinuity"], 99.0, 100.0, f"web phase component, {kw}")
    # A fixed asymmetric shape is not irregular for the web index.
    res = web(*synth(h2=0.3))
    _check(res["CoreFM_Web099"], 98.0, 100.0, "web Core FM, second harmonic 0.3")
    _check(res["CoreFM_Web099_SampEn_Excess"], 0.0, 0.01, "SampEn excess of a periodic contour")


def test_figure_layout():
    """The figure has a fixed size and is drawn for a 2.2 result, a result
    without vibrato and a 2.0.3 result."""
    import matplotlib
    matplotlib.use("Agg")
    from PIL import Image
    t, f0 = synth()
    results = [desktop(t, f0)[0], desktop(t, np.full(t.size, 220.0))[0]]
    opts = dict(DYN_OPTS)
    opts.update(vd.DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS)
    results.append(_quiet(vir.analyze_integrated_vibrato_regularity,
                          _quiet(vd.analyze_vibrato_dynamics, t, f0, options=opts), None, INT_OPTS))
    with tempfile.TemporaryDirectory() as tmp:
        for i, result in enumerate(results):
            path = os.path.join(tmp, f"fig{i}.png")
            _quiet(vir.plot_integrated_regularity_panel, result, filename="a_long_file_name_" * 8 + ".wav",
                   save_path=path, show_figure=False)
            with Image.open(path) as im:
                assert im.size == (5550, 3420), im.size


# ---------------------------------------------------------------------------
# Second round (grid of synthetic voices through the GUI)
# ---------------------------------------------------------------------------

def test_web_phase_with_a_short_gap_in_every_cycle():
    """A periodic contour whose deep trough loses 5 frames (25 ms) in every
    cycle, as the outlier filter does to sin + 0.4 cos2, keeps a phase
    component of 100; the gaps are bridged up to 30 ms."""
    t, f0 = synth(dur=4.0, h2=0.4)
    full = cycles_of(t, f0)
    cents = 1200.0 * np.log2(f0 / np.median(f0))
    gapped = f0.copy()
    troughs = [i for i in range(1, t.size - 1) if cents[i] < cents[i - 1] and cents[i] <= cents[i + 1] and cents[i] < -60]
    for i in troughs:
        gapped[i - 2:i + 3] = np.nan
    assert len(troughs) >= 18 and np.isnan(gapped).sum() == 5 * len(troughs)
    res = wc.compute_web_corefm(full, t, gapped, [(0.0, 4.0)])
    _check(res["CoreFM_Web099_PhaseContinuity"], 99.0, 100.0, "web phase component with 25 ms gaps")
    _check(res["CoreFM_Web099"], 97.0, 100.0, "web Core FM with 25 ms gaps")
    assert res["CoreFM_Web099_Note"] == ""
    for h2 in (0.1, 0.2, 0.4, 0.6):
        _check(web(*synth(dur=4.0, h2=h2))["CoreFM_Web099_PhaseContinuity"], 99.0, 100.0,
               f"web phase component, second harmonic {h2}")
    assert np.array_equal(np.isnan(wc._bridge_short_gaps(np.array([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, 8.0]), 2)),
                          [False, False, False, False, True, True, True, False])


def _ramp(dur=4.0, ext_from=50.0, ext_to=50.0, rate_from=5.5, rate_to=5.5):
    t = np.arange(0.0, dur, 1.0 / FS)
    rate = rate_from + (rate_to - rate_from) * t / dur
    phase = 2 * np.pi * np.cumsum(rate) / FS
    ext = ext_from + (ext_to - ext_from) * t / dur
    return t, 220.0 * 2.0 ** (ext * np.sin(phase) / 1200.0)


def test_slow_trend_is_not_cycle_to_cycle_variability():
    """A linear extent ramp or rate drift is reported as a trend and does
    not lower dynamic stability or the rolling CVs."""
    t = np.arange(0.0, 4.0, 0.01)
    line = 10.0 + 10.0 * t
    _check(float(np.max(np.abs(vir.slow_trend(t, line, 0.9) - line))), 0.0, 1e-9, "slow_trend of a straight line")
    cases = {"extent 50 -> 10 c": dict(ext_from=50.0, ext_to=10.0), "extent 10 -> 50 c": dict(ext_from=10.0, ext_to=50.0),
             "rate 5 -> 7 Hz": dict(rate_from=5.0, rate_to=7.0)}
    for name, kw in cases.items():
        tt, ff = _ramp(**kw)
        integ = desktop(tt, ff)[0]
        _check(integ.dynamic_stability_component, 98.0, 100.0, f"dynamic stability, {name}")
        _check(integ.rolling_consistency_component, 97.0, 100.0, f"rolling consistency, {name}")
        if "extent" in name:
            _check(integ.dynamic_stability_cv_extent_percent, 0.0, 1.5, f"CV extent about the trend, {name}")
            _check(integ.total_cv_extent_percent, 25.0, 50.0, f"total CV extent, {name}")
            _check(integ.extent_trend_range_percent, 80.0, 140.0, f"extent trend range, {name}")
            _check(abs(integ.rolling_extent_drift_cents_per_s), 9.0, 11.0, f"extent drift slope, {name}")
        else:
            _check(integ.dynamic_stability_cv_rate_percent, 0.0, 1.0, f"CV rate about the trend, {name}")
            _check(integ.rate_trend_range_percent, 20.0, 40.0, f"rate trend range, {name}")
            _check(integ.rolling_rate_drift_hz_per_s, 0.45, 0.55, f"rate drift slope, {name}")
        res = web(tt, ff)
        _check(res["CoreFM_Web099_DynamicStability"], 98.0, 100.0, f"web dynamic stability, {name}")
        _check(res["CoreFM_Web099_RollingConsistency"], 97.0, 100.0, f"web rolling consistency, {name}")
    # Cycle-to-cycle variability is still seen in full: 20 % extent variability.
    with_trend = _mean_over_seeds(lambda a, b: desktop(a, b)[0].dynamic_stability_cv_extent_percent, ext_cyc_sd=0.2)
    total = _mean_over_seeds(lambda a, b: desktop(a, b)[0].total_cv_extent_percent, ext_cyc_sd=0.2)
    _check(with_trend / total, 0.75, 1.0, "share of cycle-to-cycle extent variability kept after the trend")


def test_web_interruption_is_fragmentation_not_variability():
    """Two stretches of the same regular vibrato with a second of straight
    tone between them: fragmentation above zero, CVs and rolling untouched."""
    t = np.arange(0.0, 5.0, 1.0 / FS)
    on = (t < 2.0) | (t >= 3.0)
    f0 = 220.0 * 2.0 ** (50.0 * on * np.sin(2 * np.pi * 5.5 * t) / 1200.0)
    full = cycles_of(t, f0)
    groups = wc.cycle_groups(sorted(full, key=lambda c: c["start_time_s"]))
    assert groups.max() == 1, groups
    res = wc.compute_web_corefm(full, t, f0, [(0.0, float(t[-1]))])
    _check(res["CoreFM_Web099_Fragmentation"], 25.0, 100.0, "web fragmentation of an interrupted vibrato")
    _check(res["CoreFM_Web099_RollingConsistency"], 97.0, 100.0, "web rolling consistency of an interrupted vibrato")
    _check(res["CoreFM_Web099_DynamicStability"], 75.0, 95.0, "web dynamic stability of an interrupted vibrato")
    whole = web(*synth(dur=5.0))
    _check(whole["CoreFM_Web099_Fragmentation"], 0.0, 0.0, "web fragmentation of an uninterrupted vibrato")


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed} of {len(tests)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
