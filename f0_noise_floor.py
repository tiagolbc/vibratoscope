"""Broadband F0-tracker noise floor relative to the vibrato half-extent.

Author: Tiago Lima Bicalho Cruz

Desktop implementation of the diagnostic introduced in VibratoScope Web 0.9.9.
The F0 contour (cents, native tracker frame rate) is high-pass filtered above
50 Hz (35 Hz when the frame rate is between 90 and 125 Hz, 25 Hz below 90 Hz)
with two forward-backward passes of a second-order Butterworth section. This
band excludes the vibrato fundamental and its first harmonics (5 x 9 Hz =
45 Hz; at the lower cutoffs only the first three or two) and contains mainly
frame-to-frame measurement noise. The robust standard deviation of the
residual (1.4826 x MAD) is corrected for the fraction of the white-noise
bandwidth that the filter passes, giving the broadband noise SD in cents.

The ratio to the mean half-extent is reported because cycle-to-cycle CVs,
jitter-type measures and Core FM respond to that ratio. Levels: low below
2.5 %, moderate from 2.5 % to 6 %, high from 6 %. These thresholds come
from the web 0.9.9 implementation; they are descriptive and have not been
validated against perceptual or physiological criteria.

Limitation: the correction assumes that the frame noise is white. Trackers
whose analysis windows overlap give correlated frame noise, which has less
power in the high band; the broadband SD is then underestimated (by a factor
of 2 to 3.5 for noise averaged over 2 to 5 frames). The value is therefore a
lower bound of the tracker noise. Regions are pooled as the root of the
sample-weighted mean variance (2.2.0; a weighted mean of SDs until 2.1.1).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, freqz

NOISE_FLOOR_MODERATE_PERCENT = 2.5
NOISE_FLOOR_HIGH_PERCENT = 6.0


def _fill_nans(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return x
    idx = np.arange(x.size)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _pass_fraction(b, a, n=4000) -> float:
    """Fraction of white-noise power passed by two filtfilt passes.

    Each filtfilt pass has amplitude response |H|^2, so two passes give |H|^4
    and a power response |H|^8.
    """
    w, h = freqz(b, a, worN=n)
    return float(max(0.05, np.mean(np.abs(h) ** 8)))


def tracker_noise_floor(cents: Sequence[float], fs: float) -> Dict[str, float]:
    """Noise SD (cents) of one contiguous F0 track sampled at ``fs`` Hz."""
    # 2.2.0: 35 Hz for frame rates of 90-125 Hz (25 Hz until 2.1.1), so that
    # the third to fifth harmonics of a fast vibrato are not counted as noise.
    cutoff = 50.0 if fs >= 2.5 * 50.0 else (35.0 if fs >= 90.0 else 25.0)
    out = {"sigma_cents": np.nan, "cutoff_hz": cutoff, "samples": 0}
    x = np.asarray(cents, dtype=float)
    if not (fs > 2.2 * cutoff):
        return out
    mask = np.isfinite(x)
    if mask.sum() < 60:
        return out
    filled = _fill_nans(x)
    b, a = butter(2, cutoff, btype="highpass", fs=fs)
    high = filtfilt(b, a, filtfilt(b, a, filled))
    resid = []
    for i in range(3, x.size - 3):
        if mask[i - 3:i + 4].all():
            resid.append(high[i])
    if len(resid) < 50:
        return out
    resid = np.asarray(resid)
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    sigma = 1.4826 * mad / np.sqrt(_pass_fraction(b, a))
    return {"sigma_cents": float(sigma), "cutoff_hz": cutoff, "samples": int(resid.size)}


def noise_floor_for_regions(times, f0_hz, regions: Optional[Iterable[Tuple[float, float]]],
                            mean_half_extent_cents: float) -> Dict[str, object]:
    """Pooled noise floor over the analysed regions of a native F0 track.

    The sigma of each region is weighted by its number of usable residual
    samples. ``f0_hz`` may contain NaN or non-positive values for unvoiced
    frames.
    """
    times = np.asarray(times, dtype=float)
    f0 = np.asarray(f0_hz, dtype=float)
    f0 = np.where(np.isfinite(f0) & (f0 > 0), f0, np.nan)
    d = np.diff(times)
    d = d[np.isfinite(d) & (d > 0)]
    result = {"F0NoiseFloor_SD_cents": np.nan, "F0NoiseFloor_Ratio_to_HalfExtent_%": np.nan,
              "F0NoiseFloor_Level": "unavailable", "F0NoiseFloor_Cutoff_Hz": np.nan,
              "F0NoiseFloor_Samples": 0}
    if d.size == 0 or np.sum(np.isfinite(f0)) < 60:
        return result
    fs = 1.0 / float(np.median(d))
    ref = np.nanmedian(f0)
    cents = 1200.0 * np.log2(f0 / ref)
    regions = list(regions or [(times[0], times[-1])])
    sig, wts, cutoff = [], [], np.nan
    for t0, t1 in regions:
        m = (times >= t0) & (times <= t1)
        r = tracker_noise_floor(cents[m], fs)
        cutoff = r["cutoff_hz"]
        if np.isfinite(r["sigma_cents"]) and r["samples"] > 0:
            sig.append(r["sigma_cents"])
            wts.append(r["samples"])
    if not sig:
        result["F0NoiseFloor_Cutoff_Hz"] = cutoff
        return result
    sigma = float(np.sqrt(np.average(np.square(sig), weights=wts)))
    ratio = (100.0 * sigma / mean_half_extent_cents
             if np.isfinite(mean_half_extent_cents) and mean_half_extent_cents > 0 else np.nan)
    if not np.isfinite(ratio):
        level = "unavailable"
    elif ratio >= NOISE_FLOOR_HIGH_PERCENT:
        level = "high"
    elif ratio >= NOISE_FLOOR_MODERATE_PERCENT:
        level = "moderate"
    else:
        level = "low"
    result.update({"F0NoiseFloor_SD_cents": sigma, "F0NoiseFloor_Ratio_to_HalfExtent_%": ratio,
                   "F0NoiseFloor_Level": level, "F0NoiseFloor_Cutoff_Hz": cutoff,
                   "F0NoiseFloor_Samples": int(np.sum(wts))})
    return result
