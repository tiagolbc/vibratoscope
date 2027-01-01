"""From sound to vibrato: each pitch method, followed by the cycle analysis.

The other checks in this folder start from an ideal F0 contour. These start from
a sound. It is a band-limited sawtooth whose F0 is exactly
f0 * 2 ** (half_extent / 1200 * sin(2 * pi * rate * t)), rendered by another
package, `music` (https://github.com/ttm/music), so that neither the sound nor
the expected values come from the code under test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from music.core.synths.frequency_path import bandlimited_frequency_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core  # noqa: E402
import filters  # noqa: E402
import pitch  # noqa: E402
import utils  # noqa: E402

SR = 22050  # the rate at which pitch.load_audio reads files
SECONDS = 4.0


def vibrato_sound(f0, rate_hz, half_extent_cents):
    t = np.arange(int(SECONDS * SR)) / SR
    cents = half_extent_cents * np.sin(2.0 * np.pi * rate_hz * t)
    sound = bandlimited_frequency_path(
        f0 * 2.0 ** (cents / 1200.0), sample_rate=SR, waveform="sawtooth")
    return (0.5 * sound / np.max(np.abs(sound))).astype(np.float32)


def praat(sound, folder):
    path = folder / "vibrato.wav"
    sf.write(path, sound, SR, subtype="PCM_24")
    return pitch.extract_pitch_with_praat(str(path), save_txt=False)


def pyin(sound, folder):
    return pitch.extract_pitch_with_yin(sound, SR)


def hps(sound, folder):
    return pitch.extract_pitch_with_hps(sound, SR, None)


def sfeeds(sound, folder):
    return pitch.extract_pitch_with_sfeeds(sound, SR)


# Share of the true extent that each method has to keep between 4.5 and 7.5 Hz.
# Every frame averages F0 over its length, so the extent comes out smaller, and
# more so for faster vibrato. SFEEDS has the longest frame (100 ms) and loses
# the most: about 10% at 4.5 Hz and 25% at 7.5 Hz. The rate is not affected.
LEAST_SHARE = {praat: 0.9, pyin: 0.9, hps: 0.9, sfeeds: 0.72}


def measure(times, f0):
    """Median rate and half extent, with the calls and defaults of the program."""
    t, cents = utils.resample_to_uniform_time(times, utils.convert_to_cents(f0), new_sr=100)
    filtered = filters.preprocess_vibrato_contour(cents, fs=100.0)
    _, _, _, extents, t_valid, raw, index = core.detect_vibrato_cycles(t, cents, filtered)
    rows = core.compute_cycle_parameters(t_valid, raw, extents, index)
    middle = [r for r in rows if 0.5 < r["center_time_s"] < SECONDS - 0.5]
    return (float(np.nanmedian([r["vibrato_rate_hz"] for r in middle])),
            float(np.nanmedian([r["half_extent_cents"] for r in middle])))


@pytest.mark.parametrize("rate_hz", [4.5, 6.0, 7.5])
@pytest.mark.parametrize("f0", [131.0, 262.0, 523.0])
@pytest.mark.parametrize("method", [praat, pyin, hps, sfeeds])
def test_rate_and_extent(method, f0, rate_hz, tmp_path):
    times, track = method(vibrato_sound(f0, rate_hz, 80.0), tmp_path)
    rate, extent = measure(times, track)
    assert rate == pytest.approx(rate_hz, abs=0.05)
    assert LEAST_SHARE[method] * 80.0 < extent < 1.02 * 80.0
