"""Regression checks for the VibratoScope 2.2.1 corrections.

C26: SFEEDS could follow the third (or the sixth) harmonic in the whole
     recording; the octave guard of pYIN and REAPER now also covers it.
C27: the F0 contour was drawn on a frequency axis of its own over the
     spectrogram, so a correct contour did not lie on the first harmonic.

Every signal is synthetic, with known F0, rate and extent.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core  # noqa: E402
import filters  # noqa: E402
import pitch  # noqa: E402
import spectrogram  # noqa: E402
import utils  # noqa: E402

SR = 22050


def _check(value, low, high, label):
    if not (np.isfinite(value) and low <= value <= high):
        raise AssertionError(f"{label}: {value} not in [{low}, {high}]")


def _true_f0(t, f0, rate=5.5, half_extent=50.0):
    return f0 * 2.0 ** (half_extent * np.sin(2.0 * np.pi * rate * t) / 1200.0)


def _voice(f0, levels_db, duration=1.6, rate=5.5, half_extent=50.0):
    """Sum of harmonics with the given levels (dB) and an exact phase."""
    t = np.arange(int(duration * SR)) / SR
    fine = np.arange(int(duration * SR) * 4) / (4.0 * SR)
    phase = (2.0 * np.pi * np.cumsum(_true_f0(fine, f0, rate, half_extent)) / (4.0 * SR))[::4]
    y = np.zeros_like(t)
    for h, level in enumerate(levels_db, start=1):
        y += 10.0 ** (level / 20.0) * np.sin(h * phase + 0.7 * h * h)
    return 0.5 * y / np.max(np.abs(y))


def _sfeeds(y, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return pitch.extract_pitch_with_sfeeds(y, SR, fmin=50.0, fmax=1500.0, **kwargs)


def _deviation(times, f0, true_f0):
    good = np.isfinite(f0)
    return 1200.0 * np.log2(f0[good] / _true_f0(times[good], true_f0))


# Third harmonic 20 dB above the first two, as /a/ sung near C4
STRONG_THIRD = [-20, -20, 0, -8, -14, -20, -26]
# First harmonic strongest, as /i/ or /u/ near C5
STRONG_FIRST = [0, -10, -18, -26, -32]


def test_sfeeds_third_harmonic_is_corrected():
    y = _voice(260.0, STRONG_THIRD)
    times, f0 = _sfeeds(y, octave_guard=False)
    _check(float(np.nanmedian(f0)) / 260.0, 2.9, 3.1, "first pass, multiple of F0")
    assert pitch.LAST_OCTAVE_GUARD_INFO["status"] == "disabled"

    times, f0 = _sfeeds(y)
    info = dict(pitch.LAST_OCTAVE_GUARD_INFO)
    assert info["tracker"] == "sfeeds" and info["status"] == "corrected", info
    assert info["harmonic"] == 3, info
    _check(float(np.nanmedian(f0)), 258.0, 262.0, "corrected median F0")
    _check(float(np.mean(np.isfinite(f0))), 0.99, 1.0, "voiced fraction")
    _check(float(np.max(np.abs(_deviation(times, f0, 260.0)))), 0.0, 40.0, "largest deviation (cents)")


def _rate_and_extent(times, f0, start, end):
    good = np.isfinite(f0)
    t, cents = utils.resample_to_uniform_time(times[good], utils.convert_to_cents(f0[good]), new_sr=100)
    filtered = filters.preprocess_vibrato_contour(cents, fs=100.0)
    _, _, _, extents, t_valid, raw, index = core.detect_vibrato_cycles(t, cents, filtered)
    rows = core.compute_cycle_parameters(t_valid, raw, extents, index)
    rows = [r for r in rows if start < r["center_time_s"] < end]
    rate = float(np.nanmedian([r["vibrato_rate_hz"] for r in rows]))
    peak_to_peak = []
    for r in rows:
        half_period = 0.5 / rate
        near = np.abs(t - r["center_time_s"]) <= half_period
        peak_to_peak.append(np.ptp(cents[near]))
    return rate, 0.5 * float(np.median(peak_to_peak))


def test_sfeeds_correction_keeps_rate_and_extent_with_a_weak_fundamental():
    """Singer's formant case: H1 22 dB below H3, with noise at the level of H1.

    Measuring the fundamental instead of dividing the harmonic gave the right
    octave and a wrong rate and extent on a recorded baritone note.
    """
    y = _voice(350.0, [-22, -14, 0, -6, -16], duration=3.0)
    y = y + 0.02 * np.random.default_rng(7).standard_normal(y.size)
    times, harmonic = _sfeeds(y, octave_guard=False)
    times, f0 = _sfeeds(y)
    info = dict(pitch.LAST_OCTAVE_GUARD_INFO)
    assert info["status"] == "corrected" and info["harmonic"] == 3, info
    _check(float(np.nanmedian(f0)), 346.0, 354.0, "median F0")
    rate_h, extent_h = _rate_and_extent(times, harmonic, 0.4, 2.6)
    rate, extent = _rate_and_extent(times, f0, 0.4, 2.6)
    _check(rate, 5.4, 5.6, "vibrato rate after the correction")
    _check(abs(rate - rate_h), 0.0, 0.01, "change of the rate")
    _check(abs(extent - extent_h), 0.0, 0.5, "change of the extent (cents)")


def test_sfeeds_contour_that_changes_harmonic_is_put_on_one():
    """Frames on H1, on H3 and an octave below F0 in the same note."""
    y = _voice(260.0, STRONG_THIRD)
    times, harmonic = _sfeeds(y, octave_guard=False)
    mixed = harmonic.copy()
    mixed[150:220] = harmonic[150:220] / 3.0
    mixed[300:330] = harmonic[300:330] / 6.0
    anchor_times, anchor_f0 = pitch.estimate_f0_anchor(y, SR, 50.0, 1500.0)
    with contextlib.redirect_stdout(io.StringIO()):
        f0, number, again = pitch._sfeeds_on_one_harmonic(y, SR, times, mixed, anchor_times, anchor_f0)
    assert number == 3 and again == 100, (number, again)
    assert np.all(np.isfinite(f0) == np.isfinite(harmonic))
    _check(float(np.nanmax(np.abs(1200.0 * np.log2(3.0 * f0 / harmonic)))), 0.0, 2.0, "difference from the plain contour (cents)")


def test_sfeeds_correct_contour_is_unchanged():
    y = _voice(520.0, STRONG_FIRST)
    t0, first = _sfeeds(y, octave_guard=False)
    t1, guarded = _sfeeds(y)
    assert pitch.LAST_OCTAVE_GUARD_INFO["status"] == "agrees"
    assert np.array_equal(t0, t1) and np.array_equal(first, guarded, equal_nan=True)


def test_sfeeds_saved_contour_is_the_returned_one():
    y = _voice(260.0, STRONG_THIRD, duration=0.8)
    with tempfile.TemporaryDirectory() as folder:
        times, f0 = _sfeeds(y, file_path=os.path.join(folder, "note.wav"))
        saved = np.genfromtxt(os.path.join(folder, "note_pitch_sfeeds.txt"), skip_header=1, delimiter="\t")
    assert saved.shape[0] == len(f0)
    _check(float(np.nanmax(np.abs(saved[:, 1] - f0))), 0.0, 1e-3, "saved minus returned F0 (Hz)")


def _plot(kind, folder, f0=262.0, **kwargs):
    y = _voice(f0, STRONG_FIRST, duration=1.5)
    path = os.path.join(folder, "note.wav")
    sf.write(path, y, SR)
    t = np.arange(0.0, 1.5, 0.005)
    fig, ax = plt.subplots(figsize=(10, 5))
    spectrogram.plot_spectrogram(ax, y, SR, t, _true_f0(t, f0), kind, path, "praat", pitch_ylim=(50.0, 1500.0), **kwargs)
    fig.canvas.draw()
    return fig, ax


def _drawn_ridge(ax, f0, times):
    """Frequency of the strongest drawn cell within a fourth of F0."""
    if ax.images:
        image = ax.images[0]
        values = np.asarray(image.get_array())
        x0, x1, y0, y1 = image.get_extent()
        freqs = y0 + (np.arange(values.shape[0]) + 0.5) * (y1 - y0) / values.shape[0]
        cols = x0 + (np.arange(values.shape[1]) + 0.5) * (x1 - x0) / values.shape[1]
    else:
        mesh = ax.collections[0]
        xy = mesh.get_coordinates()
        freqs = 0.5 * (xy[:-1, 0, 1] + xy[1:, 0, 1])
        cols = 0.5 * (xy[0, :-1, 0] + xy[0, 1:, 0])
        values = np.asarray(mesh.get_array()).reshape(len(freqs), len(cols))
    near = (freqs > f0 / 1.33) & (freqs < 1.33 * f0)
    return np.array([freqs[near][np.argmax(values[near, np.argmin(np.abs(cols - t))])] for t in times])


def test_f0_contour_lies_on_the_first_harmonic():
    with tempfile.TemporaryDirectory() as folder:
        for kind, tolerance in (("standard", 8.0), ("mel", 8.0), ("praat_narrow", 15.0), ("cqt", 6.0)):
            fig, ax = _plot(kind, folder)
            assert len(fig.axes) == 1, f"{kind}: separate F0 axis"
            line = ax.lines[0]
            times = np.linspace(0.3, 1.2, 40)
            drawn = np.interp(times, line.get_xdata(), line.get_ydata())
            _check(abs(float(np.median(drawn - _drawn_ridge(ax, 262.0, times)))), 0.0, tolerance,
                   f"{kind}: F0 line minus first harmonic (Hz)")
            low, high = ax.get_ylim()
            assert low < np.min(line.get_ydata()) and high > np.max(line.get_ydata()), f"{kind}: contour outside the view"
            _check(ax.get_xlim()[1] - ax.get_xlim()[0], 1.35, 1.6, f"{kind}: time range of the view")
            plt.close(fig)


def test_first_view_keeps_six_harmonics():
    view = spectrogram._spectrogram_view_top
    _check(view(np.full(50, 130.0), 5000), 1000.0, 1000.0, "C3: at least 1000 Hz")
    _check(view(np.full(50, 262.0), 5000), 1571.0, 1573.0, "C4: six harmonics")
    _check(view(np.full(50, 1000.0), 5000), 5000.0, 5000.0, "C6: not above the spectrogram")
    _check(view(np.r_[np.full(50, 130.0), np.full(5, 1400.0)], 5000), 1400.0, 1700.0, "the contour is never cut")
    _check(view(np.array([np.nan]), 5000), 5000.0, 5000.0, "no F0")


def test_separate_axis_remains_available():
    with tempfile.TemporaryDirectory() as folder:
        fig, ax = _plot("standard", folder, shared_f0_axis=False)
        assert len(fig.axes) == 2
        _check(fig.axes[1].get_ylim()[1], 1500.0, 1500.0, "upper limit of the separate axis")
        _check(ax.get_ylim()[1], 5000.0, 5000.0, "upper limit of the spectrogram")
        plt.close(fig)


def main():
    tests = [
        test_sfeeds_third_harmonic_is_corrected,
        test_sfeeds_correction_keeps_rate_and_extent_with_a_weak_fundamental,
        test_sfeeds_contour_that_changes_harmonic_is_put_on_one,
        test_sfeeds_correct_contour_is_unchanged,
        test_sfeeds_saved_contour_is_the_returned_one,
        test_f0_contour_lies_on_the_first_harmonic,
        test_first_view_keeps_six_harmonics,
        test_separate_axis_remains_available,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} checks of 2.2.1 passed.")


if __name__ == "__main__":
    main()
