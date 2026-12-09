"""Headless self-test of an installed or frozen VibratoScope build.

Author: Tiago Lima Bicalho Cruz

Synthesizes a harmonic tone with a sinusoidal 5.5 Hz, 50-cent vibrato,
tracks it with Praat (parselmouth), runs the dynamics and integrated
regularity layers, and writes the results to a JSON file. Used by the build
workflow to check that the bundled application can analyse audio:

    VibratoScope --selftest result.json
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np


def run_selftest(out_path: str) -> int:
    import soundfile as sf
    import gui_pyside6_fixed  # checks that every GUI module is bundled
    from pitch import extract_pitch_with_praat
    from vibrato_dynamics import analyze_vibrato_dynamics, DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS
    from vibrato_integrated_regularity import analyze_integrated_vibrato_regularity

    sr = 44100
    t = np.arange(0.0, 3.0, 1.0 / sr)
    cents = 50.0 * np.sin(2.0 * np.pi * 5.5 * t)
    f0 = 220.0 * 2.0 ** (cents / 1200.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    y = sum((0.5 ** k) * np.sin((k + 1) * phase) for k in range(10))
    y = 0.3 * y / np.max(np.abs(y))

    result = {"version": str(gui_pyside6_fixed.APP_VERSION)}
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "selftest.wav")
        sf.write(wav, y, sr)
        times, freqs = extract_pitch_with_praat(wav, fmin=75.0, fmax=600.0, save_txt=False)
    ok = np.isfinite(freqs) & (freqs > 0)
    result["praat_voiced_frames"] = int(np.sum(ok))
    result["praat_median_f0_hz"] = float(np.median(freqs[ok]))

    dyn = analyze_vibrato_dynamics(times[ok], freqs[ok])
    result["dynamics_rate_hz"] = float(dyn.stable_mean_rate_hz)
    result["dynamics_extent_cents"] = float(dyn.stable_mean_extent_cents)
    legacy = dict(DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS, period_synchronous_tracks=True)
    dyn_core = analyze_vibrato_dynamics(times[ok], freqs[ok], options=legacy)
    integ = analyze_integrated_vibrato_regularity(
        dyn_core, None,
        options={"rolling_window_s": 0.5, "rolling_step_s": 0.1, "rolling_min_valid_fraction": 0.5},
    )
    result["core_fm"] = float(integ.core_fm_regularity_index)

    passed = (
        abs(result["praat_median_f0_hz"] - 220.0) < 5.0
        and abs(result["dynamics_rate_hz"] - 5.5) < 0.1
        and abs(result["dynamics_extent_cents"] - 50.0) < 5.0
        and np.isfinite(result["core_fm"])
    )
    result["passed"] = bool(passed)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(run_selftest(sys.argv[1] if len(sys.argv) > 1 else "selftest.json"))
