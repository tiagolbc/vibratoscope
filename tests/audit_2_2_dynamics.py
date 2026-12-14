"""Regression checks for the VibratoScope 2.2.0 corrections of vibrato_dynamics.py.

Each check reproduces one defect of the 2.2 audit of the dynamics module
(D1-D17 and the lesser observations) with a synthetic F0 contour of known
rate, half-extent, drift and timing, and verifies the corrected value.
Run from the package root with:
    python tests/audit_2_2_dynamics.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import vibrato_dynamics as vd  # noqa: E402

warnings.filterwarnings("ignore")

F0 = 220.0


def _hz(cents):
    return F0 * 2.0 ** (np.asarray(cents, dtype=float) / 1200.0)


def _grid(dur, hop=0.01):
    return np.arange(0.0, dur + 1e-9, hop)


def _run(t, cents, **options):
    return vd.analyze_vibrato_dynamics(t, _hz(cents), options=options or None)


def _sine(t, rate=5.5, ext=50.0, phase=0.0):
    return ext * np.sin(2.0 * np.pi * rate * t + phase)


def _check(value, low, high, name):
    assert np.isfinite(value) and low <= value <= high, f"{name}: {value} not in [{low}, {high}]"


def _jittered(dur, sigma, seed, rate=5.5, slip_deg=0.0, slip_t=None, noise=2.0):
    """Vibrato whose every cycle has period T (1 + eps), eps ~ N(0, sigma)."""
    rng = np.random.default_rng(seed)
    t = _grid(dur)
    edges = [0.0]
    while edges[-1] < dur + 1.0:
        edges.append(edges[-1] + (1.0 / rate) * max(0.3, 1.0 + sigma * rng.normal()))
    edges = np.array(edges)
    k = np.searchsorted(edges, t, side="right") - 1
    ph = 2.0 * np.pi * (k + (t - edges[k]) / (edges[k + 1] - edges[k]))
    if slip_t is not None:
        ph = ph + np.radians(slip_deg) * (t >= slip_t)
    cents = 50.0 * np.sin(ph) + rng.normal(0.0, noise, t.size)
    return t, cents, int(np.sum(edges < dur)) - 1


# ---------------------------------------------------------------------------
# Values that were correct in 2.1.1 and must stay correct
# ---------------------------------------------------------------------------

def test_steady_state_reference_values():
    t = _grid(4.0)
    r = _run(t, _sine(t))
    _check(r.stable_mean_rate_hz, 5.495, 5.505, "rate of 5.5 Hz sinusoid")
    _check(r.stable_mean_extent_cents, 49.9, 50.1, "half-extent of 50-cent sinusoid")
    _check(r.stable_cv_rate_percent, 0.0, 0.2, "CV rate of a sinusoid")
    _check(r.stable_cv_extent_percent, 0.0, 0.2, "CV extent of a sinusoid")
    _check(r.phase_slip_continuity_index, 99.0, 100.0, "slip continuity of a sinusoid")
    assert r.phase_slip_count == 0 and r.fragmentation_index == 0.0
    _check(r.stability_index, 99.0, 100.0, "stability of a sinusoid")
    # Half-extent does not depend on the vibrato rate.
    for rate in (2.5, 4.0, 7.0, 10.0, 12.0):
        r = _run(t, _sine(t, rate=rate))
        _check(r.stable_mean_rate_hz, rate - 0.01, rate + 0.01, f"rate {rate}")
        _check(r.stable_mean_extent_cents, 49.9, 50.1, f"half-extent at {rate} Hz")
    # Known trajectories: rate 5 -> 6.5 Hz and half-extent 20 -> 80 cents over 4 s.
    rate_t = 5.0 + 1.5 * t / 4.0
    r = _run(t, 50.0 * np.sin(2.0 * np.pi * np.cumsum(rate_t) / 100.0))
    ok = np.isfinite(r.dynamic_rate_hz)
    _check(np.polyfit(t[ok], r.dynamic_rate_hz[ok], 1)[0], 0.370, 0.380, "rate slope (true 0.375 Hz/s)")
    _check(np.max(np.abs(r.dynamic_rate_hz[ok] - rate_t[ok])), 0.0, 0.05, "rate track error")
    ext_t = 20.0 + 15.0 * t
    r = _run(t, ext_t * np.sin(2.0 * np.pi * 5.5 * t))
    ok = np.isfinite(r.dynamic_extent_cents)
    _check(np.polyfit(t[ok], r.dynamic_extent_cents[ok], 1)[0], 14.9, 15.1, "extent slope (true 15 c/s)")
    _check(np.max(np.abs(r.dynamic_extent_cents[ok] - ext_t[ok])), 0.0, 0.6, "extent track error")
    # Gradual onset: 20 % of 50 cents is reached at 1.10 s, the stable band at 1.375 s.
    t = _grid(5.0)
    env = 50.0 * np.clip((t - 1.0) / 0.5, 0, 1) * np.clip((3.5 - t) / 0.5, 0, 1)
    r = _run(t, env * np.sin(2.0 * np.pi * 5.5 * (t - 1.0)))
    assert r.excerpt_kind == "full_episode", r.excerpt_kind
    _check(r.vibrato_emergence_time_s, 1.08, 1.12, "emergence time (true 1.10 s)")
    _check(r.onset_stabilization_time_s, 0.25, 0.30, "onset stabilization (true 0.275 s)")


# ---------------------------------------------------------------------------
# D1-D2: edges
# ---------------------------------------------------------------------------

def test_d01_no_hilbert_wraparound():
    t = _grid(5.0)
    for rate in (5.0, 5.5, 6.0):
        # exactly flat for 1 s, then vibrato up to the end of the ROI (2.1.1: 14-22 cents at t = 0)
        r = _run(t, np.where(t >= 1.0, 50.0 * np.sin(2 * np.pi * rate * (t - 1.0)), 0.0))
        _check(np.nanmax(r.dynamic_extent_cents[(t >= 0.0) & (t <= 0.8)]), 0.0, 3.0, f"extent on the flat tone, {rate} Hz")
        # mirror case: vibrato from the start, flat for the last second (2.1.1: 68 cents at the end)
        r = _run(t, np.where(t <= 4.0, 50.0 * np.sin(2 * np.pi * rate * (t - 4.0)), 0.0))
        _check(np.nanmax(r.dynamic_extent_cents[t >= 4.2]), 0.0, 3.0, f"extent on the flat ending, {rate} Hz")


def test_d02_gain_at_core_rate_and_onset_detection():
    t = _grid(4.0)
    base = np.where(t >= 1.0, 50.0 * np.sin(2 * np.pi * 5.5 * (t - 1.0)), 0.0)
    for noise in (0.0, 1.0, 2.0, 5.0):
        for seed in range(5):
            cents = base + np.random.default_rng(seed).normal(0.0, noise, t.size)
            r = _run(t, cents)
            pre = r.dynamic_extent_cents[(t >= 0.1) & (t <= 0.8)]
            # 2.1.1: mean 14-16 cents, max 49-63 cents, onset not detected.
            _check(np.nanmax(pre), 0.0, 6.5, f"pre-vibrato extent (noise {noise})")
            assert r.onset_present and r.excerpt_kind == "onset_to_steady_excerpt", (noise, seed, r.excerpt_kind)
            _check(r.vibrato_emergence_time_s, 0.90, 1.02, "emergence of an abrupt onset at 1.00 s")
            assert not np.any(np.isfinite(r.dynamic_rate_hz[(t >= 0.1) & (t <= 0.8)])), "rate reported on a straight tone"
            _check(r.stable_mean_extent_cents, 49.0, 51.0, "stable half-extent")


# ---------------------------------------------------------------------------
# D3-D5: release
# ---------------------------------------------------------------------------

def test_d03_d04_release_end_and_destabilization_time():
    t = _grid(5.0)
    for rel_start, rel_len in ((2.5, 0.2), (2.5, 0.5), (2.5, 1.0), (3.0, 0.3), (3.0, 1.5)):
        env = 50.0 * np.clip((t - 0.8) / 0.4, 0, 1) * np.clip((rel_start + rel_len - t) / rel_len, 0, 1)
        r = _run(t, env * np.sin(2 * np.pi * 5.5 * t))
        steady_end = rel_start + 0.25 * rel_len      # half-extent leaves the 25 % band (37.5 cents)
        extinct = rel_start + 0.80 * rel_len         # half-extent falls to 20 % (10 cents)
        assert r.offset_present
        _check(r.steady_end_time_s, steady_end - 0.03, steady_end + 0.03, "steady end")
        _check(r.release_end_time_s, extinct - 0.04, extinct + 0.04, "release end (2.1.1: always the ROI end, 5.00 s)")
        _check(r.release_destabilization_time_s, 0.55 * rel_len - 0.05, 0.55 * rel_len + 0.05,
               "release destabilization time (2.1.1: always 0.010 s)")
        names = [p.name for p in r.phases]
        assert "fragmented" not in names and "release" in names and "post_vibrato" in names, names
        assert names.index("release") < names.index("post_vibrato")
    # No release: every release field is NaN.
    t = _grid(4.0)
    r = _run(t, _sine(t))
    assert not r.offset_present
    assert all(np.isnan(v) for v in (r.release_start_time_s, r.release_end_time_s, r.release_destabilization_time_s))
    # Release cut by the ROI end: started, not completed -> end and duration NaN.
    t = _grid(3.0)
    env = 50.0 * np.clip((3.15 - t) / 1.0, 0, 1)
    r = _run(t, env * np.sin(2 * np.pi * 5.5 * t))
    assert r.offset_present and np.isfinite(r.release_start_time_s)
    assert np.isnan(r.release_end_time_s) and np.isnan(r.release_destabilization_time_s)


def test_d05_crescendo_is_not_a_release():
    t = _grid(4.0)
    r = _run(t, (20.0 + 15.0 * t) * np.sin(2 * np.pi * 5.5 * t))
    assert not r.offset_present and np.isnan(r.release_start_time_s), "a growing vibrato has no release"
    assert r.excerpt_kind in {"cropped_steady_excerpt", "steady_excerpt"}, r.excerpt_kind
    assert "release" not in [p.name for p in r.phases]
    # 2.2.0 validator: "no longer stable" alone is not a weakening.
    ext = np.r_[np.full(200, 50.0), np.full(100, 80.0)]
    ok, _ = vd._validate_release_candidate(200, np.arange(300) / 100.0, ext, np.ones(300),
                                           np.r_[np.ones(200, bool), np.zeros(100, bool)], 50.0, 30, 30)
    assert not ok


# ---------------------------------------------------------------------------
# D6: fragmentation
# ---------------------------------------------------------------------------

def test_d06_fragmentation_measures_interruptions():
    # The same clean 3 s vibrato with different amounts of straight tone around it.
    for pre, post in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 2.0)):
        t = _grid(pre + 3.0 + post)
        env = np.full_like(t, 50.0)
        if pre:
            env = env * np.clip((t - pre) / 0.3, 0, 1)
        if post:
            env = env * np.clip((pre + 3.0 - t) / 0.3, 0, 1)
        r = _run(t, env * np.sin(2 * np.pi * 5.5 * t))
        # 2.1.1: 2.3, 25.6, 44.7, 51.9
        assert r.fragmentation_index == 0.0 and r.interruption_count == 0, (pre, post, r.fragmentation_index)
        _check(r.stability_index, 95.0, 100.0, "stability does not depend on surrounding straight tone")
        expected_share = (pre + post) / (pre + 3.0 + post)
        _check(r.straight_tone_share, expected_share - 0.06, expected_share + 0.06, "straight-tone share")
    # Two real interruptions of 0.4 s: three pieces of about equal length -> about 67.
    t = _grid(6.0)
    env = 50.0 * np.ones_like(t)
    for a, b in ((1.8, 2.2), (3.8, 4.2)):
        env = env * (1.0 - np.clip((t - a) / 0.1, 0, 1) * np.clip((b - t) / 0.1, 0, 1))
    r = _run(t, env * np.sin(2 * np.pi * 5.5 * t))
    assert r.interruption_count == 2, r.interruption_count
    _check(r.fragmentation_index, 60.0, 70.0, "three pieces (theory 66.7 for equal pieces)")
    # Jitter does not fragment.
    t, cents, _ = _jittered(8.0, 0.10, seed=3)
    r = _run(t, cents)
    assert r.fragmentation_index == 0.0 and r.interruption_count == 0


# ---------------------------------------------------------------------------
# D7-D9
# ---------------------------------------------------------------------------

def test_d07_drift_rate_independent_of_start_phase():
    for dur in (1.0, 2.0, 4.0):
        t = _grid(dur)
        for true in (0.0, 10.0, 25.0, -50.0):
            values = [_run(t, _sine(t, phase=ph) + true * t).drift_rate_cents_per_s
                      for ph in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
            # 2.1.1, zero drift: +/- 31 c/s at 1 s, +/- 7 at 2 s, +/- 1.75 at 4 s.
            _check(min(values), true - 0.1, true + 0.1, f"drift {true} c/s over {dur} s (min over phases)")
            _check(max(values), true - 0.1, true + 0.1, f"drift {true} c/s over {dur} s (max over phases)")
    t = _grid(0.5)   # fewer than two periods of midline: not measurable
    assert np.isnan(_run(t, _sine(t)).drift_rate_cents_per_s)


def test_d08_dynamic_range_without_edge_transients():
    for dur in (1.0, 2.0, 4.0):
        t = _grid(dur)
        for ph in (0.0, np.pi / 2):
            r = _run(t, _sine(t, phase=ph))
            # 2.1.1: up to 34 cents and 2.4 Hz at 1 s.
            _check(r.dynamic_range_extent_cents, 0.0, 0.5, f"extent range of a sinusoid, {dur} s")
            _check(r.dynamic_range_rate_hz, 0.0, 0.05, f"rate range of a sinusoid, {dur} s")
    t = _grid(4.0)
    r = _run(t, 50.0 * np.sin(2.0 * np.pi * np.cumsum(5.0 + 1.5 * t / 4.0) / 100.0))
    _check(r.dynamic_range_rate_hz, 1.25, 1.36, "rate range of a 5 -> 6.5 Hz drift (P95 - P5 = 1.35)")
    r = _run(t, (20.0 + 15.0 * t) * np.sin(2 * np.pi * 5.5 * t))
    _check(r.dynamic_range_extent_cents, 50.0, 54.5, "extent range of 20 -> 80 cents (P95 - P5 = 54)")


def test_d09_short_roi():
    for dur in (0.5, 0.75, 1.0):
        t = _grid(dur)
        for ph in (0.0, np.pi / 2):
            r = _run(t, _sine(t, phase=ph))
            # 2.1.1 at 0.5 s: CV rate 8.6-9.4 %, CV extent 10.6-13.1 %.
            _check(r.stable_mean_rate_hz, 5.48, 5.52, f"rate, {dur} s ROI")
            _check(r.stable_mean_extent_cents, 49.8, 50.2, f"half-extent, {dur} s ROI")
            _check(r.stable_cv_rate_percent, 0.0, 0.6, f"CV rate, {dur} s ROI")
            _check(r.stable_cv_extent_percent, 0.0, 0.8, f"CV extent, {dur} s ROI")
    # Shorter than min_segment_s: not analysed, nothing invented.
    t = _grid(0.3)
    r = _run(t, _sine(t))
    assert not r.vibrato_detected and np.isnan(r.stable_mean_rate_hz) and np.isnan(r.stability_index)
    assert not np.any(np.isfinite(r.dynamic_extent_cents))


# ---------------------------------------------------------------------------
# D10-D13
# ---------------------------------------------------------------------------

def test_d10_cv_rfc_is_a_variability_measure():
    t = _grid(6.0)
    r = _run(t, _sine(t))
    _check(r.stable_cv_rfc_percent, 0.0, 1.0, "CV of peak RFC, sinusoid (2.1.1: 48.5 %)")
    # Periodic asymmetric waveform: still no cycle-to-cycle variation.
    u = (5.5 * t) % 1.0
    tri = np.where(u < 0.35, -1 + 2 * u / 0.35, 1 - 2 * (u - 0.35) / 0.65)
    r = _run(t, 50.0 * tri)
    _check(r.stable_cv_rfc_percent, 0.0, 3.0, "CV of peak RFC, periodic asymmetric waveform")
    # Half-extent 50 cents +/- 20 % at 0.7 Hz: peak RFC varies with CV 20 / sqrt(2) = 14 %.
    r = _run(t, 50.0 * (1.0 + 0.2 * np.sin(2 * np.pi * 0.7 * t)) * np.sin(2 * np.pi * 5.5 * t),
             stable_extent_tolerance_ratio=0.5)
    _check(r.stable_cv_rfc_percent, 11.0, 16.5, "CV of peak RFC with 20 % extent modulation (theory 14.1 %)")


def test_d11_first_movement():
    t = _grid(5.0)
    for sign, name, phase_deg in ((+1, "upward", -90.0), (-1, "downward", +90.0)):
        for ramp in (0.15, 0.25, 0.35):
            for rate in (5.0, 5.5, 6.2):
                env = 50.0 * np.clip((t - 1.0) / ramp, 0, 1)
                r = _run(t, sign * env * np.sin(2 * np.pi * rate * (t - 1.0)))
                # 2.1.1: polarity right in 8 of 30 cases, phase anywhere in +/- 180 degrees.
                assert r.onset_present and r.initial_polarity == name, (name, ramp, rate, r.initial_polarity)
                _check(r.initial_phase_degrees, phase_deg - 10.0, phase_deg + 10.0, "initial phase")
    # Abrupt start with tracker noise.
    base = np.where(t >= 1.0, 50.0 * np.sin(2 * np.pi * 5.5 * (t - 1.0)), 0.0)
    for seed in range(5):
        r = _run(t, base + np.random.default_rng(seed).normal(0, 2.0, t.size))
        assert r.initial_polarity == "upward", r.initial_polarity
    # ROI inside the vibrato: the first movement is not in the ROI.
    t = _grid(4.0)
    r = _run(t, _sine(t))
    assert r.initial_polarity == "not_available" and np.isnan(r.initial_phase_degrees)


def test_d12_phase_slips_quarter_cycle_and_jitter():
    t = _grid(4.0)
    for deg in (90.0, 120.0, 180.0, 270.0):
        r = _run(t, 50.0 * np.sin(2 * np.pi * 5.5 * t + np.radians(deg) * (t >= 1.7)))
        # 2.1.1: 90, 120 and 270 degrees gave 0 slips and continuity 99.6-99.8.
        assert r.phase_slip_count == 1, (deg, r.phase_slip_count)
        _check(r.phase_slip_continuity_index, 60.0, 98.5, f"continuity with one {deg:.0f}-degree slip")
    # Detection rate of quarter-cycle slips at random instants, with 2-cent noise.
    hits = 0
    for seed in range(20):
        st = np.random.default_rng(500 + seed).uniform(1.5, 6.5)
        t8, clean, _ = _jittered(8.0, 0.0, seed=seed)
        _, slipped, _ = _jittered(8.0, 0.0, seed=seed, slip_deg=90.0, slip_t=st)
        hits += int(_run(t8, slipped).phase_slip_count > _run(t8, clean).phase_slip_count)
    assert hits >= 19, f"quarter-cycle slips detected: {hits} of 20"
    # False positives under cycle-to-cycle period jitter (20 excerpts of 8 s, about 880 cycles).
    rates = {}
    for sigma in (0.05, 0.10, 0.20):
        slips = cycles = 0
        for seed in range(20):
            tj, cents, n_cycles = _jittered(8.0, sigma, seed=seed)
            slips += _run(tj, cents).phase_slip_count
            cycles += n_cycles
        rates[sigma] = 100.0 * slips / cycles
    assert rates[0.05] == 0.0, rates
    assert rates[0.10] <= 0.6, rates      # measured 0.2-0.3 per 100 cycles
    assert rates[0.20] <= 6.0, rates      # measured about 4 per 100 cycles
    return rates


def test_d13_no_vibrato_gives_nan_not_50():
    assert np.isnan(vd._compute_stability_index(np.nan, np.nan, 50.0))
    assert np.isnan(vd._compute_stability_index(np.nan, np.nan, 0.0))
    t = _grid(4.0)
    for seed in range(4):
        r = _run(t, np.random.default_rng(seed).normal(0.0, 3.0, t.size))   # straight tone + 3-cent noise
        # 2.1.1: StabilityIndex 50.0, label partially_stable_vibrato, "stable" 1.6-2.5 cents at 7-9 Hz.
        assert not r.vibrato_detected and r.excerpt_kind == "no_vibrato_detected"
        assert r.dynamic_label == "no_vibrato_detected"
        for value in (r.stability_index, r.fragmentation_index, r.stable_mean_rate_hz, r.stable_mean_extent_cents,
                      r.phase_slip_continuity_index, r.phase_dynamic_continuity_index, r.dynamic_range_rate_hz,
                      r.excursion_asymmetry_percent):
            assert np.isnan(value)
        assert not np.any(np.isfinite(r.dynamic_rate_hz)) and not np.any(r.stable_mask)
        _check(r.straight_tone_share, 1.0, 1.0, "straight-tone share")
    # A small but real vibrato (15 cents) is still analysed.
    r = _run(t, _sine(t, ext=15.0))
    assert r.vibrato_detected
    _check(r.stable_mean_extent_cents, 14.9, 15.1, "15-cent vibrato")


# ---------------------------------------------------------------------------
# D14-D17
# ---------------------------------------------------------------------------

def test_d14_unvoiced_gap_is_not_bridged():
    t = _grid(4.0)
    keep = (t < 1.8) | (t > 2.4)
    r = vd.analyze_vibrato_dynamics(t[keep], _hz(_sine(t))[keep])
    tu = r.times_uniform
    gap = (tu > 1.81) & (tu < 2.39)
    # 2.1.1: 0 NaN samples, the gap was a straight line reported as release / fragmented.
    assert np.all(np.isnan(r.pitch_uniform_hz[gap])) and np.all(np.isnan(r.dynamic_extent_cents[gap]))
    assert not r.offset_present and "release" not in [p.name for p in r.phases]
    assert r.interruption_count == 1
    _check(r.fragmentation_index, 45.0, 50.5, "two pieces (theory 50 for equal pieces)")
    _check(r.stable_mean_rate_hz, 5.49, 5.51, "rate beside the gap")
    _check(r.stable_mean_extent_cents, 49.8, 50.2, "half-extent beside the gap")
    _check(r.stable_cv_extent_percent, 0.0, 0.5, "CV extent beside the gap")
    # A single missing frame (10 ms at a 5 ms hop) is still bridged.
    t5 = _grid(3.0, 0.005)
    keep = np.ones(t5.size, bool)
    keep[300] = False
    r = vd.analyze_vibrato_dynamics(t5[keep], _hz(_sine(t5))[keep])
    assert np.all(np.isfinite(r.pitch_uniform_hz)) and r.interruption_count == 0


def test_d15_envelope_and_half_peak_to_peak_extent():
    t = _grid(4.0)
    r = _run(t, _sine(t))
    _check(r.stable_mean_extent_cents, 49.9, 50.1, "envelope half-extent, sinusoid")
    _check(r.stable_half_peak_to_peak_extent_cents, 49.8, 50.2, "half peak-to-peak extent, sinusoid")
    d = vd.dynamics_result_to_dict(r)
    assert d["Dynamics_StableEnvelopeHalfExtent_cents"] == d["Dynamics_StableMeanExtent_cents"]
    # Triangle of 50 cents half peak-to-peak, rise fraction 0.25: fundamental amplitude 38.2 cents.
    u = (5.5 * t) % 1.0
    tri = np.where(u < 0.25, -1 + 2 * u / 0.25, 1 - 2 * (u - 0.25) / 0.75)
    r = _run(t, 50.0 * tri)
    _check(r.stable_mean_extent_cents, 38.0, 41.0, "envelope half-extent of a triangle (fundamental)")
    _check(r.stable_half_peak_to_peak_extent_cents, 44.5, 50.5, "half peak-to-peak extent of a triangle (true 50)")


def test_d16_frame_hop_compensation():
    for hop in (0.005, 0.010, 0.020, 0.0232):
        t = _grid(4.0, hop)
        r = _run(t, _sine(t))
        # 2.1.1: 48.57 cents at 20 ms, 47.41 cents at 23.2 ms.
        _check(r.stable_mean_extent_cents, 49.85, 50.15, f"half-extent with a {hop * 1000:.1f} ms hop")
        _check(r.stable_mean_rate_hz, 5.49, 5.51, f"rate with a {hop * 1000:.1f} ms hop")


def test_d17_feedback_uses_time_from_roi_start():
    t = _grid(5.0)
    env = 50.0 * np.clip((t - 1.0) / 0.5, 0, 1) * np.clip((3.5 - t) / 0.5, 0, 1)
    cents = env * np.sin(2 * np.pi * 5.5 * (t - 1.0))
    a = _run(t, cents)
    b = _run(t + 10.0, cents)
    assert a.teacher_feedback_lines == b.teacher_feedback_lines
    assert any("short preparation" in line for line in b.teacher_feedback_lines), b.teacher_feedback_lines
    _check(b.vibrato_emergence_time_s - a.vibrato_emergence_time_s, 9.999, 10.001, "event times stay on the input time base")
    _check(b.stable_mean_extent_cents - a.stable_mean_extent_cents, -1e-6, 1e-6, "result independent of the time origin")


# ---------------------------------------------------------------------------
# Second round: periodic non-sinusoidal vibrato and tracker dropouts
# ---------------------------------------------------------------------------

def test_periodic_second_harmonic_is_not_interrupted():
    # Grid case h2_40: 5.5 Hz, modulator sin(phi) + 0.4 sin(2 phi + pi/2) (dip at the crest), perfectly
    # periodic.  Praat drops 35-40 ms of frames on some steep flanks.  First 2.2.0 version: voiced
    # segments shorter than 0.35 s were not analysed -> InterruptionCount 2, Fragmentation 62.3,
    # Stability 79.7, slip continuity 83.1, label fragmented_or_transition_rich_vibrato.
    t = _grid(4.0, 0.005)
    ph = 2 * np.pi * 5.5 * t
    for h2 in (0.1, 0.2, 0.4, 0.6):
        cents = 50.0 * (np.sin(ph) + h2 * np.sin(2 * ph + np.pi / 2))
        keep = np.ones(t.size, dtype=bool)
        if h2 >= 0.4:
            for start in (0.31, 0.86, 1.22, 1.40, 1.77, 1.95, 2.31, 2.86, 3.77):   # dropouts seen with Praat
                keep[(t > start) & (t < start + 0.035)] = False
        r = vd.analyze_vibrato_dynamics(t[keep], _hz(cents)[keep])
        assert r.interruption_count == 0 and r.fragmentation_index == 0.0, (h2, r.interruption_count, r.fragmentation_index)
        _check(r.vibrato_present_share, 1.0, 1.0, f"vibrato present share, h2 = {h2}")
        assert r.phase_slip_count == 0, (h2, r.phase_slip_count)
        _check(r.phase_slip_continuity_index, 99.0, 100.0, f"slip continuity, h2 = {h2}")
        _check(r.stability_index, 90.0, 100.0, f"stability, h2 = {h2}")
        assert r.dynamic_label == "stable_dynamic_vibrato", (h2, r.dynamic_label)
        _check(r.stable_mean_rate_hz, 5.48, 5.52, f"rate, h2 = {h2}")
        # Core rate from whole-cycle averages (median of the instantaneous rate gave 6.2 Hz at h2 = 0.4).
        _check(r.core_rate_hz, 5.4, 5.6, f"core rate, h2 = {h2}")
        assert not np.any(np.isnan(r.pitch_uniform_hz)), "dropouts of 35 ms must be interpolated"
    # A gap longer than 0.08 s is still an interruption.
    cents = 50.0 * np.sin(ph)
    keep = (t < 1.90) | (t > 2.02)
    r = vd.analyze_vibrato_dynamics(t[keep], _hz(cents)[keep])
    assert np.any(np.isnan(r.pitch_uniform_hz)) and r.interruption_count == 1


# ---------------------------------------------------------------------------
# Third round: AM component treated like the FM tracks
# ---------------------------------------------------------------------------

def _am_tone(cents_fn, am_lag_s=0.0, depth=0.2, dur=4.0, sr=16000):
    """Sine carrier following cents_fn, amplitude 1 + depth * (FM waveform delayed by am_lag_s), 30 ms fades."""
    ta = np.arange(int(dur * sr)) / sr
    cents = cents_fn(ta)
    y = np.sin(2 * np.pi * np.cumsum(_hz(cents)) / sr)
    y = y * (1.0 + depth * cents_fn(ta - am_lag_s) / 50.0)
    k = int(0.03 * sr)
    y[:k] *= np.linspace(0, 1, k)
    y[-k:] *= np.linspace(1, 0, k)
    t = _grid(dur - 0.02, 0.005) + 0.01
    return t, _hz(cents_fn(t)), 0.5 * y, sr


def test_am_component_edges_and_coupling_statistics():
    sine = lambda x: 50.0 * np.sin(2 * np.pi * 5.5 * x)
    period = 1.0 / 5.5
    # AM exactly in phase with FM.  First 2.2.0 version on the grid file am20_inphase: r = 0.89,
    # with spikes of 5 SD at both ends of the AM component.
    t, f0, y, sr = _am_tone(sine)
    r = vd.analyze_vibrato_dynamics(t, f0, audio_signal=y, sr=sr)
    _check(r.amplitude_coupling_r, 0.99, 1.0, "FM-AM r, AM in phase")
    _check(r.amplitude_coupling_lag_s, -0.003, 0.003, "AM lag, AM in phase")
    _check(r.amfm_phase_lag_degrees, -3.0, 3.0, "AM/FM phase lag, AM in phase")
    _check(r.amfm_phase_locking_value, 0.99, 1.0, "PLV, AM in phase")
    am = np.asarray(r.amplitude_component_db, dtype=float)
    trim = int(round(r.edge_trim_s * 100))
    assert np.all(np.isnan(am[:trim])) and np.all(np.isnan(am[-trim:])), "AM component must be trimmed at the edges"
    z = (am - np.nanmean(am)) / np.nanstd(am)
    _check(np.nanmax(np.abs(z)), 1.2, 1.8, "largest |z| of the AM component (a sinusoid peaks at 1.41)")
    # AM a quarter cycle after FM, and in antiphase.
    t, f0, y, sr = _am_tone(sine, am_lag_s=0.25 * period)
    r = vd.analyze_vibrato_dynamics(t, f0, audio_signal=y, sr=sr)
    _check(r.amplitude_coupling_r, -0.06, 0.06, "FM-AM r, AM 90 degrees after FM")
    _check(r.amplitude_coupling_lag_s, 0.25 * period - 0.004, 0.25 * period + 0.004, "AM lag, 90 degrees (45.5 ms)")
    _check(r.amfm_phase_lag_degrees, 87.0, 93.0, "AM/FM phase lag, 90 degrees")
    _check(r.amfm_phase_locking_value, 0.99, 1.0, "PLV, 90 degrees")
    t, f0, y, sr = _am_tone(sine, am_lag_s=0.5 * period)
    r = vd.analyze_vibrato_dynamics(t, f0, audio_signal=y, sr=sr)
    _check(r.amplitude_coupling_r, -1.0, -0.99, "FM-AM r, AM in antiphase")
    _check(abs(r.amfm_phase_lag_degrees), 177.0, 180.0, "AM/FM phase lag, antiphase")
    # Vibrato (and its AM) starts after 1 s of straight tone: statistics over the vibrato only.
    onset = lambda x: 50.0 * np.clip((x - 1.0) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.5 * x)
    t, f0, y, sr = _am_tone(onset)
    r = vd.analyze_vibrato_dynamics(t, f0, audio_signal=y, sr=sr)
    _check(r.amplitude_coupling_r, 0.99, 1.0, "FM-AM r with a straight first second")
    _check(r.amfm_phase_locking_value, 0.99, 1.0, "PLV with a straight first second")
    # No vibrato: amplitude modulation alone gives no FM-AM statistics.
    ta = np.arange(int(4.0 * 16000)) / 16000.0
    y = 0.5 * (1.0 + 0.2 * np.sin(2 * np.pi * 5.5 * ta)) * np.sin(2 * np.pi * F0 * ta)
    t = _grid(3.98, 0.005) + 0.01
    r = vd.analyze_vibrato_dynamics(t, _hz(np.random.default_rng(0).normal(0, 1.0, t.size)), audio_signal=y, sr=16000)
    assert not r.vibrato_detected
    assert np.isnan(r.amplitude_coupling_r) and np.isnan(r.amplitude_coupling_lag_s)
    assert np.isnan(r.amfm_phase_locking_value) and r.amplitude_coupling_label == "not_available"
    assert r.amfm_phase_stability_label == "not_available"


# ---------------------------------------------------------------------------
# Lesser observations
# ---------------------------------------------------------------------------

def test_rfc_central_difference_bias():
    t = _grid(4.0)
    for rate in (5.5, 8.0, 10.0, 12.0):
        r = _run(t, _sine(t, rate=rate))
        true_mean, true_peak = 4.0 * rate * 50.0, 2.0 * np.pi * rate * 50.0
        # 2.1.1: mean |RFC| 1.8 % low at 5.5 Hz, 9.2 % low at 12 Hz.
        _check(r.stable_mean_abs_rfc_cents_per_s / true_mean, 0.98, 1.02, f"mean |RFC| at {rate} Hz")
        _check(r.stable_peak_abs_rfc_cents_per_s / true_peak, 0.99, 1.01, f"peak |RFC| at {rate} Hz")
        _check(r.stable_rfc_symmetry_percent, 98.0, 100.0, "rise/fall symmetry of a sinusoid")


def test_edge_trimming_and_track_accuracy():
    t = _grid(4.0)
    for ph in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        cents = _sine(t, phase=ph) + np.random.default_rng(1).normal(0, 0.0, t.size)
        r = _run(t, cents)
        trim = int(round(r.edge_trim_s * 100))
        assert trim == 9, trim     # half a period of 18 samples
        assert np.all(np.isnan(r.dynamic_extent_cents[:trim])) and np.all(np.isnan(r.dynamic_rate_hz[-trim:]))
        inner = slice(trim, t.size - trim)
        # 2.1.1: 38.8-63.4 cents and 4.58-6.60 Hz in the first / last samples.
        _check(np.max(np.abs(r.dynamic_extent_cents[inner] - 50.0)), 0.0, 0.5, "half-extent track up to the trimmed edge")
        _check(np.max(np.abs(r.dynamic_rate_hz[inner] - 5.5)), 0.0, 0.03, "rate track up to the trimmed edge")


def test_centred_period_average():
    x = np.zeros(101)
    x[50] = 1.0
    y = vd._nan_moving_average(x, vd._odd_window(18))
    nz = np.flatnonzero(y > 0)
    assert nz.mean() == 50.0, "period average must be centred (2.1.1: half a sample late with an even window)"


def test_legacy_options_reproduce_2_1_1():
    t = _grid(4.0)
    opts = dict(vd.DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS, period_synchronous_tracks=True)
    # Same contour as audit test T29: phase advanced by one sample.
    r = vd.analyze_vibrato_dynamics(t, _hz(_sine(t + 0.01)), options=opts)
    assert r.definitions_version == "2.1"
    # Values of VibratoScope 2.1.1 for this contour (audit T29).
    _check(r.stable_mean_rate_hz, 5.4945, 5.4955, "legacy rate")
    _check(r.stable_mean_extent_cents, 50.165, 50.175, "legacy half-extent")
    _check(r.stable_cv_rate_percent, 2.495, 2.505, "legacy CV rate")
    _check(r.stable_cv_extent_percent, 3.405, 3.415, "legacy CV extent")
    _check(r.stable_mean_abs_rfc_cents_per_s, 879.5, 880.5, "legacy mean |RFC|")


def test_figure_axes_and_canvas():
    import matplotlib.pyplot as plt
    from PIL import Image
    t = _grid(4.0)
    r = _run(t + 12.0, _sine(t))
    figures = []
    original_close = plt.close
    plt.close = lambda fig=None: figures.append(fig)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dyn.png")
            vd.plot_vibrato_dynamics_panel(r, filename="x.wav", save_path=path)
            size_a = Image.open(path).size
            fig = figures[-1]
            pitch_axis = fig.axes[0]
            lo, hi = pitch_axis.get_ylim()
            # 2.1.1: 0-238 Hz for data between 213.7 and 226.4 Hz, and x from 0 for data at 12-16 s.
            assert 200.0 < lo < 213.7 and 226.4 < hi < 240.0, (lo, hi)
            assert pitch_axis.get_xlim()[0] > 11.0, pitch_axis.get_xlim()
            labels = " ".join(ax.get_ylabel() for ax in fig.axes)
            assert "Half-extent (cents)" in labels and "Rate (Hz)" in labels and "(Hz)" in pitch_axis.get_ylabel()
            assert "\n" not in fig._suptitle.get_text()
            # Same canvas with and without the audio panel.
            sr = 8000
            ta = np.arange(0, 4.0, 1.0 / sr)
            y = (1.0 + 0.2 * np.sin(2 * np.pi * 5.5 * ta)) * np.sin(2 * np.pi * np.cumsum(_hz(_sine(ta))) / sr)
            r2 = vd.analyze_vibrato_dynamics(t, _hz(_sine(t)), audio_signal=y, sr=sr)
            vd.plot_vibrato_dynamics_panel(r2, filename="x.wav", save_path=path)
            assert Image.open(path).size == size_a
    finally:
        plt.close = original_close
        for fig in figures:
            original_close(fig)


def main():
    tests = [
        test_steady_state_reference_values,
        test_d01_no_hilbert_wraparound,
        test_d02_gain_at_core_rate_and_onset_detection,
        test_d03_d04_release_end_and_destabilization_time,
        test_d05_crescendo_is_not_a_release,
        test_d06_fragmentation_measures_interruptions,
        test_d07_drift_rate_independent_of_start_phase,
        test_d08_dynamic_range_without_edge_transients,
        test_d09_short_roi,
        test_d10_cv_rfc_is_a_variability_measure,
        test_d11_first_movement,
        test_d12_phase_slips_quarter_cycle_and_jitter,
        test_d13_no_vibrato_gives_nan_not_50,
        test_d14_unvoiced_gap_is_not_bridged,
        test_d15_envelope_and_half_peak_to_peak_extent,
        test_d16_frame_hop_compensation,
        test_d17_feedback_uses_time_from_roi_start,
        test_periodic_second_harmonic_is_not_interrupted,
        test_am_component_edges_and_coupling_statistics,
        test_rfc_central_difference_bias,
        test_edge_trimming_and_track_accuracy,
        test_centred_period_average,
        test_legacy_options_reproduce_2_1_1,
        test_figure_axes_and_canvas,
    ]
    failed = 0
    for test in tests:
        try:
            extra = test()
            print(f"PASS: {test.__name__}" + (f"  {extra}" if extra else ""))
        except AssertionError as exc:
            failed += 1
            print(f"FAIL: {test.__name__}: {exc}")
    if failed:
        print(f"{failed} of {len(tests)} dynamics audit checks FAILED.")
        return 1
    print(f"All {len(tests)} dynamics audit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
