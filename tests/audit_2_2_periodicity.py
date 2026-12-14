"""Checks of the EXPERIMENTAL cycle-to-cycle periodicity module (2.2.0).

Author: Tiago Lima Bicalho Cruz

Every check uses a synthetic vibrato contour whose irregularity is known by
construction and compares the result with that truth. Run from the package
root with:
    python tests/audit_2_2_periodicity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import vibrato_periodicity as vp  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)


def _modulator(dur=4.0, rate=5.5, ext=50.0, rate_cv=0.0, ext_cv=0.0, rate_end=None, ext_end=None,
               h2=0.0, h3=0.0, noise_cents=0.0, onset_s=0.0, gaps=(), seed=0, fs=100.0, phase0=0.0):
    """Vibrato contour in cents. Period and half-extent are drawn independently
    for every cycle (rate_cv, ext_cv); rate_end / ext_end give a linear drift."""
    rng = np.random.default_rng(seed)
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    T, A, tt = [], [], -phase0 / rate
    while tt < dur + 1:
        frac = min(max(tt, 0.0) / dur, 1.0)
        r = rate + (0 if rate_end is None else (rate_end - rate) * frac)
        e = ext + (0 if ext_end is None else (ext_end - ext) * frac)
        Tk = (1.0 / r) * max(0.3, 1 + rate_cv * rng.standard_normal())
        T.append(Tk)
        A.append(e * max(0.05, 1 + ext_cv * rng.standard_normal()))
        tt += Tk
    T = np.array(T)
    b = -phase0 / rate + np.concatenate([[0], np.cumsum(T)])
    k = np.clip(np.searchsorted(b, t, side="right") - 1, 0, len(T) - 1)
    ph = 2 * np.pi * (k + (t - b[k]) / T[k])
    amp = np.interp(t, 0.5 * (b[:-1] + b[1:]), A)
    x = amp * (np.sin(ph) + h2 * np.sin(2 * ph + np.pi / 2) + h3 * np.sin(3 * ph))
    if onset_s > 0:
        x = x * np.clip((t - onset_s) / 0.3, 0, 1)
    for g0, g1 in gaps:
        w = np.ones(n)
        w[(t >= g0) & (t <= g1)] = 0
        kk = int(0.08 * fs)
        ker = np.hanning(2 * kk + 1)
        x = x * np.convolve(w, ker / ker.sum(), mode="same")
    if noise_cents > 0:
        nz = sosfiltfilt(butter(4, 25 / (fs / 2), output="sos"), rng.standard_normal(n))
        x = x + nz * noise_cents / nz.std()
    return t, x


def _run(**kw):
    t, x = _modulator(**kw)
    return vp.analyze_periodicity(t, x, unit="cents")


def _mean(key, **kw):
    return float(np.mean([_run(seed=s, **kw)[key] for s in SEEDS]))


def _check(value, lo, hi, label):
    if not (np.isfinite(value) and lo <= value <= hi):
        raise AssertionError(f"{label}: got {value}, expected within [{lo}, {hi}]")


def _is_nan_result(r, label, status_prefix=None):
    for key in ("index", "S", "loss_rate", "loss_extent", "loss_shape_noise"):
        if np.isfinite(r[key]):
            raise AssertionError(f"{label}: {key} = {r[key]}, expected NaN (status {r['status']})")
    if not isinstance(r["status"], str) or not r["status"] or r["status"] == "ok":
        raise AssertionError(f"{label}: status {r['status']!r}")
    if status_prefix and not r["status"].startswith(status_prefix):
        raise AssertionError(f"{label}: status {r['status']!r}, expected {status_prefix}*")


def test_perfect_sinusoid_is_100():
    """Invariance: a periodic sinusoid scores 100 whatever its rate, half-extent,
    duration and contour sampling rate."""
    worst = 100.0
    for rate in (4.5, 5.5, 6.5, 7.5):
        for ext in (20.0, 50.0, 150.0):
            for dur in (1.5, 3.0, 6.0):
                for fs in (50.0, 100.0, 200.0):
                    r = _run(rate=rate, ext=ext, dur=dur, fs=fs)
                    _check(r["index"], 99.5, 100.0 + 1e-9, f"sinusoid {rate} Hz {ext} c {dur} s fs {fs}")
                    _check(r["coverage"], 0.999, 1.0, f"coverage, sinusoid {rate} Hz {dur} s fs {fs}")
                    worst = min(worst, r["index"])
    print(f"      108 sinusoids: lowest index {worst:.3f}")


def test_rate_range_and_start_phase():
    """3 to 9 Hz at 50 to 200 Hz contour rate (the prototype returned nothing
    for 7.5 Hz at 100 Hz: its autocorrelation search took two periods)."""
    worst = 100.0
    for rate in (3.0, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0):
        for fs in (50.0, 100.0, 200.0):
            for phase0 in (0.0, 0.3, 0.7):
                r = _run(rate=rate, fs=fs, phase0=phase0)
                _check(r["index"], 99.5, 100.0 + 1e-9, f"rate {rate} fs {fs} phase {phase0}")
                _check(r["rate_hz"], rate * 0.99, rate * 1.01, f"rate found for {rate} Hz fs {fs}")
                worst = min(worst, r["index"])
    print(f"      72 cases 3-9 Hz: lowest index {worst:.3f}")


def test_input_in_hz_and_f0_invariance():
    t, x = _modulator(rate_cv=0.05, noise_cents=5.0, seed=1)
    ref = vp.analyze_periodicity(t, x, unit="cents")["index"]
    for f0 in (110.0, 220.0, 660.0):
        got = vp.analyze_periodicity(t, f0 * 2.0 ** (x / 1200.0), unit="hz")["index"]
        _check(got - ref, -0.05, 0.05, f"index difference, F0 {f0} Hz against cents input")
    # A slow pitch drift (200 cents over 4 s) below the vibrato band costs nothing.
    got = vp.analyze_periodicity(t, x + 50.0 * t, unit="cents")["index"]
    _check(got - ref, -0.3, 0.3, "index difference with a 50 cents/s pitch drift")


def test_periodic_non_sinusoidal_shapes():
    for h2 in (0.1, 0.2, 0.4):
        r = _run(h2=h2)
        _check(r["index"], 99.5, 100.0 + 1e-9, f"periodic shape h2 = {h2}")
    # Double-peaked cycle (third harmonic 0.5): one cycle per period, not two.
    r = _run(h3=0.5)
    _check(r["index"], 99.5, 100.0 + 1e-9, "double-peaked cycle (h3 = 0.5)")
    _check(r["rate_hz"], 5.45, 5.55, "rate of the double-peaked cycle")
    # Strong second harmonic: the raw contour crosses zero twice per period.
    r = _run(h2=0.9)
    _check(r["rate_hz"], 5.45, 5.55, "rate with h2 = 0.9")
    _check(r["index"], 99.0, 100.0 + 1e-9, "periodic shape h2 = 0.9")


def test_rate_jitter_graded_and_assigned_to_rate():
    idx, share = [], []
    for cv in (0.02, 0.05, 0.10, 0.20):
        i = _mean("index", rate_cv=cv)
        lr = _mean("loss_rate", rate_cv=cv)
        idx.append(i)
        share.append(lr / (1.0 - i / 100.0))
    if not all(a > b + 0.3 for a, b in zip([100.0] + idx[:-1], idx)):
        raise AssertionError(f"rate jitter not monotonic: {idx}")
    for cv, s in zip((2, 5, 10, 20), share):
        _check(s, 0.80, 1.05, f"share of the loss assigned to rate at {cv} % jitter")
    print("      jitter 2/5/10/20 %: index " + " / ".join(f"{v:.1f}" for v in idx)
          + "; rate share " + " / ".join(f"{100 * v:.0f} %" for v in share))


def test_extent_variability_graded_and_assigned_to_extent():
    idx, share = [], []
    for cv in (0.10, 0.20, 0.40):
        i = _mean("index", ext_cv=cv)
        idx.append(i)
        share.append(_mean("loss_extent", ext_cv=cv) / (1.0 - i / 100.0))
    if not all(a > b + 0.1 for a, b in zip([100.0] + idx[:-1], idx)):
        raise AssertionError(f"extent variability not monotonic: {idx}")
    for cv, s in zip((10, 20, 40), share):
        _check(s, 0.70, 1.05, f"share of the loss assigned to extent at {cv} % variability")
    # Low sensitivity by construction: 40 % costs only a few points.
    _check(idx[-1], 90.0, 98.0, "index at 40 % extent variability")
    print("      extent variability 10/20/40 %: index " + " / ".join(f"{v:.1f}" for v in idx)
          + "; extent share " + " / ".join(f"{100 * v:.0f} %" for v in share))


def test_noise_graded_and_assigned_to_shape_noise():
    idx, share = [], []
    for nz in (5.0, 10.0, 20.0):
        i = _mean("index", noise_cents=nz)
        idx.append(i)
        share.append(_mean("loss_shape_noise", noise_cents=nz) / (1.0 - i / 100.0))
    if not all(a > b + 0.3 for a, b in zip([100.0] + idx[:-1], idx)):
        raise AssertionError(f"noise not monotonic: {idx}")
    for nz, s in zip((5, 10, 20), share):
        _check(s, 0.60, 1.05, f"share of the loss in shape/noise at {nz} cents noise")
    print("      noise 5/10/20 cents: index " + " / ".join(f"{v:.1f}" for v in idx)
          + "; shape/noise share " + " / ".join(f"{100 * v:.0f} %" for v in share))


def test_slow_trends_are_nearly_free():
    """A slow drift of rate or half-extent is not cycle-to-cycle irregularity
    (the prototype gave 85.8 for 5 -> 7 Hz)."""
    out = []
    for end in (5.5, 6.0, 7.0):
        r = _run(rate=5.0, rate_end=end)
        _check(r["index"], 99.5, 100.0 + 1e-9, f"rate drift 5 -> {end} Hz")
        expected = 100.0 * (end - 5.0) / 4.0 / ((5.0 + end) / 2.0)
        _check(r["rate_trend_pct_per_s"], 0.7 * expected, 1.3 * expected, f"rate trend, 5 -> {end} Hz")
        out.append(f"5->{end} Hz {r['index']:.2f} (trend {r['rate_trend_pct_per_s']:+.1f} %/s)")
    for a, b in ((50.0, 30.0), (50.0, 10.0), (10.0, 50.0), (30.0, 50.0)):
        r = _run(ext=a, ext_end=b)
        _check(r["index"], 99.5, 100.0 + 1e-9, f"extent ramp {a} -> {b} cents")
        if np.sign(r["extent_trend_pct_per_s"]) != np.sign(b - a):
            raise AssertionError(f"extent trend sign, {a} -> {b}: {r['extent_trend_pct_per_s']}")
        out.append(f"{a:.0f}->{b:.0f} c {r['index']:.2f} (trend {r['extent_trend_pct_per_s']:+.1f} %/s)")
    print("      " + "; ".join(out))


def test_interruptions_are_not_paired_across():
    # (1) Vibrato that stops and restarts on a held note (no unvoiced gap).
    r = _run(gaps=((1.5, 2.1),))
    pt = r["detail"]["pair_times"]
    if np.any((pt > 1.42) & (pt < 2.18)):
        raise AssertionError(f"pair inside the interruption: {pt}")
    if r["runs"] != 2:
        raise AssertionError(f"vibrato runs = {r['runs']}, expected 2")
    _check(r["index"], 99.0, 100.0 + 1e-9, "index with one interruption")
    _check(r["coverage"], 0.70, 0.90, "coverage with a 0.6 s interruption in 4 s")

    # (2) Unvoiced gap with a phase jump of half a cycle: pairing across it
    # would give a strongly negative similarity.
    t = np.arange(0, 4.0, 0.01)
    x = 50.0 * np.sin(2 * np.pi * 5.5 * t)
    x[t >= 2.0] = 50.0 * np.sin(2 * np.pi * 5.5 * t[t >= 2.0] + np.pi)
    gap = (t >= 1.9) & (t < 2.1)
    x_nan = x.copy()
    x_nan[gap] = np.nan
    for label, tt, xx in (("NaN frames", t, x_nan), ("missing frames", t[~gap], x[~gap])):
        r = vp.analyze_periodicity(tt, xx, unit="cents")
        if r["voiced_runs"] != 2 or r["runs"] != 2:
            raise AssertionError(f"{label}: voiced runs {r['voiced_runs']}, vibrato runs {r['runs']}, expected 2 and 2")
        pt = r["detail"]["pair_times"]
        if np.any((pt > 1.75) & (pt < 2.25)):
            raise AssertionError(f"{label}: pair across the gap: {pt}")
        _check(r["index"], 99.5, 100.0 + 1e-9, f"index, unvoiced gap with phase jump ({label})")
        _check(float(np.min(r["detail"]["pair_S"])), 0.98, 1.0 + 1e-9, f"lowest pair similarity ({label})")

    # (3) A gap of 0.05 s is bridged, one of 0.12 s is not.
    for width, runs in ((0.05, 1), (0.12, 2)):
        xx = 50.0 * np.sin(2 * np.pi * 5.5 * t)
        xx[(t >= 2.0) & (t < 2.0 + width - 1e-9)] = np.nan
        r = vp.analyze_periodicity(t, xx, unit="cents")
        if r["voiced_runs"] != runs:
            raise AssertionError(f"gap of {width} s: {r['voiced_runs']} voiced run(s), expected {runs}")
        _check(r["index"], 99.5, 100.0 + 1e-9, f"index with a {width} s gap")

    # (4) Onset: the straight part before the vibrato is not covered.
    r = _run(onset_s=2.0)
    _check(r["coverage"], 0.35, 0.60, "coverage, vibrato in the second half only")
    if r["runs"] != 1:
        raise AssertionError(f"onset: vibrato runs = {r['runs']}")


def test_no_vibrato_gives_nan_and_status():
    t = np.arange(0, 3.0, 0.01)
    rng = np.random.default_rng(0)
    cases = {
        "straight tone": (t, 220.0 * np.ones_like(t), "hz"),
        "straight tone with 1 cent noise": (t, rng.standard_normal(t.size), "cents"),
        "glide (4 semitones in 3 s)": (t, 220.0 * 2.0 ** (t * 4 / 36.0), "hz"),
        "fast glide (4 semitones in 0.3 s)": (t, 220.0 * 2.0 ** (np.clip((t - 1) / 0.3, 0, 1) * 4 / 12.0), "hz"),
        "half-extent 8 cents": (t, 8.0 * np.sin(2 * np.pi * 5.5 * t), "cents"),
        "half-extent 0.5 cents": (t, 0.5 * np.sin(2 * np.pi * 5.5 * t), "cents"),
    }
    for label, (tt, vv, unit) in cases.items():
        _is_nan_result(vp.analyze_periodicity(tt, vv, unit=unit), label, "no_vibrato_detected")
    # F0 noise without vibrato (20 cents, band-limited to 25 Hz).
    for seed in range(6):
        _, x = _modulator(ext=0.0, noise_cents=20.0, seed=seed)
        _is_nan_result(vp.analyze_periodicity(t, x[: t.size], unit="cents"), f"noise only, seed {seed}")
    # Too short: fewer than 3 valid pairs.
    r = _run(dur=0.8)
    _is_nan_result(r, "0.8 s of vibrato", "too_few_cycle_pairs")
    # Degenerate input.
    _is_nan_result(vp.analyze_periodicity([], [], unit="hz"), "empty input")
    _is_nan_result(vp.analyze_periodicity(t, np.full(t.size, np.nan), unit="hz"), "all-NaN input")
    summary = vp.periodicity_result_to_dict(vp.analyze_periodicity(t, cases["straight tone"][1]))
    if np.isfinite(summary["Periodicity_Index_0_100"]) or summary["Periodicity_DefinitionsVersion"] != "experimental-2.2.0":
        raise AssertionError(f"summary of a straight tone: {summary}")


def test_budget_is_additive():
    worst = 0.0
    for kw in (dict(), dict(rate_cv=0.1), dict(ext_cv=0.4), dict(noise_cents=20.0), dict(h2=0.4, rate_cv=0.2, ext_cv=0.2, noise_cents=10.0),
               dict(gaps=((1.0, 1.5), (2.5, 3.0))), dict(rate=5.0, rate_end=7.0)):
        for seed in SEEDS:
            r = _run(seed=seed, **kw)
            err = abs((1.0 - r["S"]) - (r["loss_rate"] + r["loss_extent"] + r["loss_shape_noise"]))
            worst = max(worst, err)
            if not err < 1e-9:
                raise AssertionError(f"budget does not add up for {kw}: {err}")
            if not (-1.0 - 1e-12 <= r["S"] <= 1.0 + 1e-12 and abs(r["index"] - 100.0 * max(r["S"], 0.0)) < 1e-9):
                raise AssertionError(f"index / S inconsistent for {kw}: {r['index']}, {r['S']}")
    print(f"      largest budget error {worst:.1e}")


def test_regions_are_combined_by_pairs():
    a = vp.periodicity_result_to_dict(_run(dur=6.0))
    b = vp.periodicity_result_to_dict(_run(dur=2.0, rate_cv=0.2, seed=1))
    c = vp.periodicity_result_to_dict(_run(ext=0.5))
    both = vp.combine_periodicity_summaries([a, b, c])
    na, nb = a["Periodicity_Pairs"], b["Periodicity_Pairs"]
    for key in ("Periodicity_S", "Periodicity_Loss_Rate", "Periodicity_Loss_Extent", "Periodicity_Loss_ShapeNoise"):
        expected = (na * a[key] + nb * b[key]) / (na + nb)
        _check(both[key] - expected, -1e-12, 1e-12, f"pair-weighted {key}")
    if both["Periodicity_Pairs"] != na + nb:
        raise AssertionError(f"pairs: {both['Periodicity_Pairs']} != {na + nb}")
    total = both["Periodicity_Loss_Rate"] + both["Periodicity_Loss_Extent"] + both["Periodicity_Loss_ShapeNoise"]
    _check(total - (1.0 - both["Periodicity_S"]), -1e-9, 1e-9, "budget of the combination")
    if not both["Periodicity_Status"].startswith("ok (2 of 3"):
        raise AssertionError(both["Periodicity_Status"])
    none = vp.combine_periodicity_summaries([c, c])
    if np.isfinite(none["Periodicity_Index_0_100"]) or not none["Periodicity_Status"].startswith("no_region_scored"):
        raise AssertionError(f"combination of two straight tones: {none}")
    if set(vp.periodicity_empty_dict()) != set(both):
        raise AssertionError("summary keys differ between the default and the combined dictionary")


def main():
    tests = [
        test_perfect_sinusoid_is_100,
        test_rate_range_and_start_phase,
        test_input_in_hz_and_f0_invariance,
        test_periodic_non_sinusoidal_shapes,
        test_rate_jitter_graded_and_assigned_to_rate,
        test_extent_variability_graded_and_assigned_to_extent,
        test_noise_graded_and_assigned_to_shape_noise,
        test_slow_trends_are_nearly_free,
        test_interruptions_are_not_paired_across,
        test_no_vibrato_gives_nan_and_status,
        test_budget_is_additive,
        test_regions_are_combined_by_pairs,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} periodicity checks passed.")


if __name__ == "__main__":
    main()
