"""Numerical regression checks for VibratoScope 2.0.2 corrections.

Run from the package root with:
    python tests/validation_suite.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import sawtooth

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core
import filters
import pitch
import regularity
import research_profile
import utils
import vibrato_dynamics
import vibrato_modulation_shape


def _sine_pitch(rate_hz: float, extent_cents: float = 100.0, duration_s: float = 5.0,
                sample_rate: int = 1000, phase_rad: float = 0.0):
    t = np.arange(int(duration_s * sample_rate), dtype=float) / sample_rate
    cents = extent_cents * np.sin(2.0 * np.pi * rate_hz * t + phase_rad)
    f0 = 220.0 * (2.0 ** (cents / 1200.0))
    return t, cents, f0


def _assert_close(value, target, tolerance, label):
    if not np.isfinite(value) or abs(value - target) > tolerance:
        raise AssertionError(f"{label}: got {value}, expected {target} ± {tolerance}")


def test_uniform_grid():
    grid = utils.make_uniform_time_grid(0.003, 1.007, 100.0)
    steps = np.diff(grid)
    _assert_close(float(np.max(np.abs(steps - 0.01))), 0.0, 1e-12, "uniform-grid step")
    assert grid[-1] <= 1.007 + 1e-12


def test_core_subsample_rate_and_extent():
    for rate in (4.0, 6.0, 8.0, 9.0):
        measured_rates = []
        measured_extents = []
        for phase in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
            t, cents, _ = _sine_pitch(rate, phase_rad=float(phase), duration_s=3.0)
            tu, cu = utils.resample_to_uniform_time(t, cents, new_sr=100.0)
            filt = filters.preprocess_vibrato_contour(cu, fs=100.0, lowcut=3.0, highcut=9.0, order=4)
            _, _, _, ext, tv, raw, idx = core.detect_vibrato_cycles(
                tu, cu, filt, prominence=5.0, distance=5, smoothing_window=3,
                extent_source="raw",
            )
            rows = core.compute_cycle_parameters(tv, raw, ext, idx)
            centers = np.asarray([r["center_time_s"] for r in rows], dtype=float)
            keep = (centers > 0.5) & (centers < 2.5)
            measured_rates.append(np.nanmedian(np.asarray([r["vibrato_rate_hz"] for r in rows])[keep]))
            measured_extents.append(np.nanmedian(np.asarray([r["half_extent_cents"] for r in rows])[keep]))
        _assert_close(float(np.nanmedian(measured_rates)), rate, 0.01, f"core rate {rate}")
        _assert_close(float(np.nanmedian(measured_extents)), 100.0, 0.25, f"core extent {rate}")


def test_regularity_no_grid_jitter():
    for rate in (4.0, 6.0, 8.0, 12.0, 14.0):
        t, _, f0 = _sine_pitch(rate)
        result = regularity.analyze_vibrato_regularity(t, f0)
        _assert_close(result.mean_rate_hz, rate, 0.02, f"regularity rate {rate}")
        if result.jitter_local_percent > 0.5:
            raise AssertionError(f"regularity jitter {rate}: {result.jitter_local_percent}%")


def test_research_profile_rate():
    for rate in (4.0, 6.0, 8.0, 12.0):
        t, _, f0 = _sine_pitch(rate)
        result = research_profile.analyze_research_profile(t, f0, filename="synthetic.wav")
        _assert_close(result.full_mean_rate_hz, rate, 0.03, f"profile rate {rate}")
        _assert_close(result.full_mean_hoe_cents, 100.0, 0.75, f"profile HoE {rate}")


def test_dynamic_extent_rate_invariance():
    for rate in (2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0):
        t, _, f0 = _sine_pitch(rate)
        result = vibrato_dynamics.analyze_vibrato_dynamics(
            t, f0, options={"compute_amplitude_coupling": False}
        )
        mask = (result.times_uniform > 1.0) & (result.times_uniform < 4.0)
        extent = float(np.nanmedian(result.dynamic_extent_cents[mask]))
        rate_measured = float(np.nanmedian(result.dynamic_rate_hz[mask]))
        _assert_close(extent, 100.0, 1.0, f"dynamic extent {rate}")
        _assert_close(rate_measured, rate, 0.02, f"dynamic rate {rate}")


def test_modulation_shape_fast_sine():
    for rate in (8.0, 12.0, 14.0):
        t, _, f0 = _sine_pitch(rate)
        dyn = vibrato_dynamics.analyze_vibrato_dynamics(
            t, f0, options={"compute_amplitude_coupling": False}
        )
        shape = vibrato_modulation_shape.analyze_modulation_shape_from_dynamics(dyn)
        if shape.shape_label != "sinusoidal_like":
            raise AssertionError(f"shape {rate}: {shape.shape_label}")
        if not np.isfinite(shape.sine_template_nrmse) or shape.sine_template_nrmse > 0.01:
            raise AssertionError(f"shape NRMSE {rate}: {shape.sine_template_nrmse}")




def test_modulation_shape_non_sinusoidal():
    t = np.arange(5000, dtype=float) / 1000.0
    triangle_cents = 100.0 * sawtooth(2.0 * np.pi * 6.0 * t, width=0.5)
    f0 = 220.0 * (2.0 ** (triangle_cents / 1200.0))
    dyn = vibrato_dynamics.analyze_vibrato_dynamics(
        t, f0, options={"compute_amplitude_coupling": False}
    )
    shape = vibrato_modulation_shape.analyze_modulation_shape_from_dynamics(dyn)
    if shape.shape_label == "sinusoidal_like":
        raise AssertionError("triangle modulation was incorrectly classified as sinusoidal")


def test_hps_alignment():
    sr = 22050
    duration = 1.0
    for f0_true in (110.0, 220.0, 440.0, 700.0):
        t = np.arange(int(sr * duration), dtype=float) / sr
        y = sum((1.0 / h) * np.sin(2.0 * np.pi * h * f0_true * t) for h in range(1, 6))
        _, f0 = pitch.extract_pitch_with_hps(y, sr, None, fmin=50.0, fmax=1500.0)
        measured = float(np.nanmedian(f0))
        _assert_close(measured, f0_true, 7.0, f"HPS {f0_true}")


def main():
    tests = [
        test_uniform_grid,
        test_core_subsample_rate_and_extent,
        test_regularity_no_grid_jitter,
        test_research_profile_rate,
        test_dynamic_extent_rate_invariance,
        test_modulation_shape_fast_sine,
        test_modulation_shape_non_sinusoidal,
        test_hps_alignment,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} numerical validation checks passed.")


if __name__ == "__main__":
    main()
