from __future__ import annotations

"""
vibrato_integrated_regularity.py
================================

Integrated regularity module for Vibrato Scope 2.0.

This module does not replace the existing analysis layers. Instead, it combines
what the software already computes into a single higher-level interpretation of
vibrato regularity.

Expected inputs
---------------
1. dynamics_result
   A VibratoDynamicsResult-like object produced by vibrato_dynamics.py.
   The module is duck-typed on purpose, so it also works if the object gains
   new fields in future versions.

2. regularity_result, optional
   A RegularityResult-like object produced by regularity.py. If provided, its
   nonlinear regularity index, Sample Entropy, DET, L, CV-rate, and CV-extent
   are incorporated into the integrated score.

Main additions
--------------
- rolling-window rate/extent stability;
- phase-sensitive regularity summary;
- upper/lower excursion balance summary;
- AM/FM phase-coupling summary when amplitude modulation is available;
- integrated regularity index with transparent component scores;
- CSV-friendly summary and time-series exports;
- optional multi-panel plot for reports.

Interpretation principle
------------------------
Missing metrics are not automatically treated as bad. For example, if raw audio
is unavailable and AM/FM phase locking cannot be estimated, the AM/FM component
is simply omitted and the remaining weights are redistributed.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

try:
    from scipy.signal import hilbert, find_peaks
except Exception:  # pragma: no cover - scipy is expected in Vibrato Scope
    hilbert = None
    find_peaks = None


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------

INTEGRATED_REGULARITY_DEFAULTS: Dict[str, float | str | bool] = {
    # Rolling analysis over continuous dynamic rate/extent tracks
    "rolling_window_s": 0.50,
    "rolling_step_s": 0.10,
    "rolling_min_valid_fraction": 0.50,

    # Rolling upper/lower excursion analysis around the de-drifted vibrato midline
    "excursion_window_s": 0.50,
    "excursion_step_s": 0.10,
    "excursion_min_valid_fraction": 0.50,

    # Caps used to transform raw variability into 0-100 component scores
    "rate_cv_cap_percent": 20.0,
    "extent_cv_cap_percent": 35.0,
    "rfc_cv_cap_percent": 60.0,
    "fragmentation_cap": 100.0,
    "phase_slip_fraction_cap": 0.20,
    "asymmetry_cap_percent": 40.0,
    "rolling_instability_cap": 100.0,

    # Score consistency rules.
    # These do not say the singer failed to produce an onset.
    # They only prevent a selected acoustic excerpt with high fragmentation
    # from being labelled as highly integrated regularity.
    "fragmentation_soft_cap_threshold": 60.0,
    "fragmentation_hard_cap_threshold": 80.0,
    "low_dynamic_stability_threshold": 55.0,
    "high_rolling_instability_threshold": 45.0,
    "fragmented_low_stability_cap": 69.9,
    "transition_rich_cap": 74.9,

    # Rolling window instability terms
    "rolling_rate_cv_weight": 0.35,
    "rolling_extent_cv_weight": 0.35,
    "rolling_rate_delta_weight": 0.15,
    "rolling_extent_delta_weight": 0.15,
    "rolling_rate_delta_cap_ratio": 0.30,
    "rolling_extent_delta_cap_ratio": 0.40,

    # Integrated score weights. Missing components are ignored and weights are
    # redistributed across available components.
    "weight_dynamic_stability": 0.30,
    "weight_nonlinear_regularity": 0.20,
    "weight_phase_continuity": 0.15,
    "weight_excursion_balance": 0.10,
    "weight_amfm_phase_locking": 0.10,
    "weight_rolling_consistency": 0.15,

    # Reliability thresholds
    "min_duration_for_high_reliability_s": 1.20,
    "min_duration_for_moderate_reliability_s": 0.75,
    "min_valid_samples_for_high_reliability": 80,
    "min_valid_samples_for_moderate_reliability": 45,
}


INTEGRATED_REGULARITY_OPTION_HELP: Dict[str, str] = {
    "rolling_window_s": (
        "Rolling window duration in seconds. Larger windows provide smoother "
        "rate/extent stability estimates, while smaller windows preserve faster "
        "local changes."
    ),
    "rolling_step_s": (
        "Step size between consecutive rolling windows. Smaller values produce "
        "denser time-varying regularity tracks."
    ),
    "asymmetry_cap_percent": (
        "Upper/lower excursion asymmetry value that maps to a very low symmetry "
        "score. Higher values make the metric more permissive."
    ),
    "phase_slip_fraction_cap": (
        "Fraction of phase/rate samples considered highly discontinuous. Higher "
        "values make the phase-slip continuity component more permissive. "
        "This metric does not mean that the whole vibrato event is stable; it only "
        "summarizes whether abrupt phase/rate discontinuities were detected."
    ),
}


# -----------------------------------------------------------------------------
# Data container
# -----------------------------------------------------------------------------

@dataclass
class IntegratedRegularityResult:
    """Container for the integrated vibrato regularity layer."""

    # Base identity
    duration_s: float
    excerpt_kind: str
    reliability_label: str
    integrated_label: str

    # Main integrated index
    # Backward-compatible field:
    # This remains available so older GUI/export code does not break.
    # It will now mirror the Extended Vibrato Organization Index.
    integrated_regularity_index: float
    integrated_uncapped_index: float = np.nan
    integrated_score_adjustment_note: str = ""

    # New scientifically safer split
    core_fm_regularity_index: float = np.nan
    core_fm_uncapped_index: float = np.nan
    core_fm_label: str = "not_available"
    core_fm_score_adjustment_note: str = ""

    extended_vibrato_organization_index: float = np.nan
    extended_vibrato_organization_uncapped_index: float = np.nan
    extended_vibrato_organization_label: str = "not_available"
    extended_vibrato_organization_score_adjustment_note: str = ""

    # Component scores
    dynamic_stability_component: float = np.nan
    nonlinear_regularity_component: float = np.nan
    phase_continuity_component: float = np.nan
    excursion_balance_component: float = np.nan
    amfm_phase_locking_component: float = np.nan
    rolling_consistency_component: float = np.nan

    # Core dynamics inherited from vibrato_dynamics.py
    stability_index: float = np.nan
    fragmentation_index: float = np.nan
    stable_mean_rate_hz: float = np.nan
    stable_mean_extent_cents: float = np.nan
    stable_cv_rate_percent: float = np.nan
    stable_cv_extent_percent: float = np.nan
    stable_cv_rfc_percent: float = np.nan
    stable_rfc_symmetry_percent: float = np.nan

    # Phase-sensitive summary
    initial_polarity: str = "not_available"
    initial_phase_rad: float = np.nan
    initial_phase_degrees: float = np.nan
    phase_continuity_index: float = np.nan
    phase_slip_count: int = 0
    phase_slip_rate_per_s: float = np.nan
    phase_slip_fraction: float = np.nan

    # Upper/lower excursion summary
    upper_excursion_mean_cents: float = np.nan
    lower_excursion_mean_cents: float = np.nan
    excursion_asymmetry_percent: float = np.nan
    excursion_balance_label: str = "not_available"

    # AM/FM coupling summary
    amplitude_coupling_r: float = np.nan
    amplitude_coupling_lag_s: float = np.nan
    amplitude_coupling_label: str = "not_available"
    amfm_phase_lag_rad: float = np.nan
    amfm_phase_lag_degrees: float = np.nan
    amfm_phase_locking_value: float = np.nan
    amfm_phase_stability_label: str = "not_available"

    # Nonlinear regularity summary inherited from regularity.py when available
    nonlinear_regular_index: float = np.nan
    sample_entropy: float = np.nan
    determinism: float = np.nan
    line_length: float = np.nan
    nonlinear_cv_rate_percent: float = np.nan
    nonlinear_cv_extent_percent: float = np.nan
    nonlinear_jitter_local_percent: float = np.nan
    nonlinear_shimmer_local_percent: float = np.nan

    # Rolling-window summary
    rolling_mean_instability_index: float = np.nan
    rolling_peak_instability_index: float = np.nan
    rolling_mean_consistency_index: float = np.nan
    rolling_rate_drift_hz_per_s: float = np.nan
    rolling_extent_drift_cents_per_s: float = np.nan
    rolling_window_s: float = np.nan
    rolling_step_s: float = np.nan

    # Time series for export/plotting
    times_uniform: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    dynamic_rate_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    dynamic_extent_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    stability_score: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    stable_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    vibrato_component_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    vibrato_phase_rad: Optional[np.ndarray] = None
    amplitude_component_db: Optional[np.ndarray] = None

    excursion_centers_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    upper_excursion_series_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    lower_excursion_series_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    excursion_asymmetry_series_percent: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    rolling_centers_s: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_rate_mean_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_rate_cv_percent: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_extent_mean_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_extent_cv_percent: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_rate_delta_abs_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_extent_delta_abs_cents: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_instability_index: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    rolling_consistency_index: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    notes: List[str] = field(default_factory=list)
    feedback_lines: List[str] = field(default_factory=list)


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def _as_float_array(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = np.ravel(arr)
    return arr


def _as_bool_array(x: Any, n: Optional[int] = None) -> np.ndarray:
    try:
        arr = np.asarray(x, dtype=bool).ravel()
    except Exception:
        arr = np.array([], dtype=bool)
    if n is not None:
        if arr.size == n:
            return arr
        out = np.zeros(n, dtype=bool)
        m = min(n, arr.size)
        if m > 0:
            out[:m] = arr[:m]
        return out
    return arr


def _finite_or_nan(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return np.nan
    return out if np.isfinite(out) else np.nan


def _get_float(obj: Any, name: str, default: float = np.nan) -> float:
    return _finite_or_nan(getattr(obj, name, default))


def _get_str(obj: Any, name: str, default: str = "") -> str:
    try:
        value = getattr(obj, name, default)
        if value is None:
            return default
        return str(value)
    except Exception:
        return default


def _get_array(obj: Any, name: str, default_len: Optional[int] = None) -> np.ndarray:
    value = getattr(obj, name, None)
    if value is None:
        if default_len is None:
            return np.array([], dtype=float)
        return np.full(default_len, np.nan, dtype=float)
    arr = _as_float_array(value)
    if default_len is not None and arr.size != default_len:
        out = np.full(default_len, np.nan, dtype=float)
        m = min(default_len, arr.size)
        if m > 0:
            out[:m] = arr[:m]
        return out
    return arr


def _safe_mean(x: np.ndarray) -> float:
    x = _as_float_array(x)
    valid = x[np.isfinite(x)]
    if valid.size == 0:
        return np.nan
    return float(np.nanmean(valid))


def _safe_std(x: np.ndarray, ddof: int = 1) -> float:
    x = _as_float_array(x)
    valid = x[np.isfinite(x)]
    if valid.size <= ddof:
        return np.nan
    return float(np.nanstd(valid, ddof=ddof))


def _cv_percent(x: np.ndarray) -> float:
    x = _as_float_array(x)
    valid = x[np.isfinite(x)]
    if valid.size < 2:
        return np.nan
    mean_val = float(np.nanmean(valid))
    if abs(mean_val) <= 1e-12:
        return np.nan
    return float(np.nanstd(valid, ddof=1) / abs(mean_val) * 100.0)


def _clip01(x: float) -> float:
    if not np.isfinite(x):
        return np.nan
    return float(np.clip(x, 0.0, 1.0))


def _score_inverse(value: float, cap: float) -> float:
    """Map smaller-is-better scalar to a 0-100 score."""
    value = _finite_or_nan(value)
    cap = max(float(cap), 1e-12)
    if not np.isfinite(value):
        return np.nan
    return float(np.clip(1.0 - abs(value) / cap, 0.0, 1.0) * 100.0)


def _score_direct_01(value: float) -> float:
    """Map larger-is-better 0-1 scalar to a 0-100 score."""
    value = _finite_or_nan(value)
    if not np.isfinite(value):
        return np.nan
    return float(np.clip(value, 0.0, 1.0) * 100.0)


def _safe_polyfit_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_float_array(x)
    y = _as_float_array(y)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return np.nan
    xv = x[valid]
    yv = y[valid]
    if np.nanmax(xv) <= np.nanmin(xv):
        return np.nan
    try:
        return float(np.polyfit(xv, yv, 1)[0])
    except Exception:
        return np.nan


def _wrap_to_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _weighted_mean_available(components: Dict[str, float], weights: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """
    Compute a weighted average with automatic weight redistribution over finite
    components. Returns the score and the effective weights actually used.
    """
    finite_items = {
        key: float(value)
        for key, value in components.items()
        if np.isfinite(_finite_or_nan(value))
    }
    if not finite_items:
        return np.nan, {}

    raw_weights = {
        key: max(0.0, float(weights.get(key, 0.0)))
        for key in finite_items.keys()
    }
    total_w = sum(raw_weights.values())
    if total_w <= 0:
        equal = 1.0 / len(finite_items)
        raw_weights = {key: equal for key in finite_items.keys()}
        total_w = 1.0

    eff_weights = {key: val / total_w for key, val in raw_weights.items()}
    score = sum(finite_items[key] * eff_weights[key] for key in finite_items.keys())
    return float(np.clip(score, 0.0, 100.0)), eff_weights


# -----------------------------------------------------------------------------
# Fallback metrics when a dynamics_result came from an older module
# -----------------------------------------------------------------------------

def _phase_metrics_from_signal(
    times: np.ndarray,
    vibrato_component: np.ndarray,
    dynamic_rate: np.ndarray,
    stable_mask: np.ndarray,
    phase_slip_fraction_cap: float = 0.20,
) -> Dict[str, float | int | str | np.ndarray]:
    """Estimate phase metrics if vibrato_dynamics.py did not export them."""
    n = len(times)
    if n < 5 or hilbert is None:
        return {
            "phase": None,
            "phase_wrapped": None,
            "initial_phase_rad": np.nan,
            "initial_phase_degrees": np.nan,
            "initial_polarity": "not_available",
            "phase_continuity_index": np.nan,
            "phase_slip_count": 0,
            "phase_slip_rate_per_s": np.nan,
            "phase_slip_fraction": np.nan,
        }

    vib = _as_float_array(vibrato_component)
    if vib.size != n:
        vib = _get_fixed_length(vib, n)

    valid = np.isfinite(vib)
    if np.sum(valid) < 5:
        return {
            "phase": None,
            "phase_wrapped": None,
            "initial_phase_rad": np.nan,
            "initial_phase_degrees": np.nan,
            "initial_polarity": "not_available",
            "phase_continuity_index": np.nan,
            "phase_slip_count": 0,
            "phase_slip_rate_per_s": np.nan,
            "phase_slip_fraction": np.nan,
        }

    vib_fill = vib.copy()
    idx = np.arange(n)
    vib_fill[~valid] = np.interp(idx[~valid], idx[valid], vib[valid])

    analytic = hilbert(vib_fill)
    phase = np.unwrap(np.angle(analytic))
    phase_wrapped = _wrap_to_pi(phase)

    # First clear sample: prefer stable region if present, otherwise largest early amplitude.
    active = valid & (np.abs(vib_fill) >= max(1.0, 0.20 * np.nanpercentile(np.abs(vib_fill[valid]), 95)))
    if np.any(stable_mask):
        active = active | stable_mask
    active_idx = np.where(active)[0]
    if active_idx.size == 0:
        idx0 = int(np.where(valid)[0][0])
    else:
        idx0 = int(active_idx[0])

    initial_phase = float(_wrap_to_pi(phase[idx0])) if np.isfinite(phase[idx0]) else np.nan
    initial_phase_deg = float(np.degrees(initial_phase)) if np.isfinite(initial_phase) else np.nan

    if idx0 + 1 < n and np.isfinite(vib_fill[idx0 + 1]) and np.isfinite(vib_fill[idx0]):
        slope = vib_fill[idx0 + 1] - vib_fill[idx0]
        if slope > 0:
            polarity = "upward"
        elif slope < 0:
            polarity = "downward"
        else:
            polarity = "uncertain"
    else:
        polarity = "not_available"

    dt = np.nanmedian(np.diff(times[np.isfinite(times)])) if np.sum(np.isfinite(times)) >= 2 else np.nan
    duration = float(times[-1] - times[0]) if n >= 2 and np.isfinite(times[-1] - times[0]) else np.nan
    if not np.isfinite(dt) or dt <= 0:
        dt = np.nan

    inst_rate = np.gradient(phase) / (2.0 * np.pi * dt) if np.isfinite(dt) else np.full(n, np.nan)
    if dynamic_rate.size == n and np.any(np.isfinite(dynamic_rate)):
        ref_rate = dynamic_rate
    else:
        ref_rate = inst_rate

    rate_valid = np.isfinite(inst_rate) & np.isfinite(ref_rate) & active
    if np.sum(rate_valid) < 5:
        slip_count = 0
        slip_fraction = np.nan
        continuity = np.nan
    else:
        median_rate = np.nanmedian(ref_rate[rate_valid])
        tolerance = max(2.0, 0.50 * abs(median_rate)) if np.isfinite(median_rate) else 2.0
        slips = np.abs(inst_rate[rate_valid] - ref_rate[rate_valid]) > tolerance
        slip_count = int(np.sum(slips))
        slip_fraction = float(np.sum(slips) / max(1, np.sum(rate_valid)))
        continuity = float(np.clip(1.0 - slip_fraction / max(phase_slip_fraction_cap, 1e-12), 0.0, 1.0))

    slip_rate = float(slip_count / duration) if np.isfinite(duration) and duration > 0 else np.nan

    return {
        "phase": phase,
        "phase_wrapped": phase_wrapped,
        "initial_phase_rad": initial_phase,
        "initial_phase_degrees": initial_phase_deg,
        "initial_polarity": polarity,
        "phase_continuity_index": continuity,
        "phase_slip_count": slip_count,
        "phase_slip_rate_per_s": slip_rate,
        "phase_slip_fraction": slip_fraction,
    }


def _get_fixed_length(arr: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan, dtype=float)
    m = min(n, arr.size)
    if m > 0:
        out[:m] = arr[:m]
    return out


def _excursion_metrics_from_signal(
    vibrato_component: np.ndarray,
    stable_mask: np.ndarray,
    asymmetry_threshold_percent: float = 10.0,
) -> Dict[str, float | str]:
    """Fallback upper/lower excursion balance around the de-drifted zero line."""
    x = _as_float_array(vibrato_component)
    if x.size < 5:
        return {
            "upper_excursion_mean_cents": np.nan,
            "lower_excursion_mean_cents": np.nan,
            "excursion_asymmetry_percent": np.nan,
            "excursion_balance_label": "not_available",
        }

    mask = np.isfinite(x)
    if stable_mask.size == x.size and np.any(stable_mask):
        mask &= stable_mask

    xv = x[mask]
    if xv.size < 5:
        xv = x[np.isfinite(x)]
    if xv.size < 5:
        return {
            "upper_excursion_mean_cents": np.nan,
            "lower_excursion_mean_cents": np.nan,
            "excursion_asymmetry_percent": np.nan,
            "excursion_balance_label": "not_available",
        }

    if find_peaks is not None and xv.size >= 8:
        prominence = max(1.0, 0.10 * np.nanpercentile(np.abs(xv), 95))
        peaks, _ = find_peaks(xv, prominence=prominence)
        troughs, _ = find_peaks(-xv, prominence=prominence)
        upper_vals = xv[peaks]
        lower_vals = np.abs(xv[troughs])
    else:
        upper_vals = xv[xv > 0]
        lower_vals = np.abs(xv[xv < 0])

    upper_vals = upper_vals[np.isfinite(upper_vals) & (upper_vals > 0)]
    lower_vals = lower_vals[np.isfinite(lower_vals) & (lower_vals > 0)]

    upper = float(np.nanmean(upper_vals)) if upper_vals.size else np.nan
    lower = float(np.nanmean(lower_vals)) if lower_vals.size else np.nan

    if np.isfinite(upper) and np.isfinite(lower) and (upper + lower) > 0:
        asym = float(100.0 * (upper - lower) / (upper + lower))
        if abs(asym) <= asymmetry_threshold_percent:
            label = "balanced"
        elif asym > 0:
            label = "upper_dominant"
        else:
            label = "lower_dominant"
    else:
        asym = np.nan
        label = "not_available"

    return {
        "upper_excursion_mean_cents": upper,
        "lower_excursion_mean_cents": lower,
        "excursion_asymmetry_percent": asym,
        "excursion_balance_label": label,
    }


def _amfm_phase_metrics_from_components(
    fm_component: np.ndarray,
    am_component: Optional[np.ndarray],
) -> Dict[str, float | str]:
    """Fallback phase-locking metrics between FM and AM components."""
    if am_component is None or hilbert is None:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }

    fm = _as_float_array(fm_component)
    am = _as_float_array(am_component)
    n = min(fm.size, am.size)
    if n < 10:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }
    fm = fm[:n]
    am = am[:n]
    valid = np.isfinite(fm) & np.isfinite(am)
    if np.sum(valid) < 10:
        return {
            "amfm_phase_lag_rad": np.nan,
            "amfm_phase_lag_degrees": np.nan,
            "amfm_phase_locking_value": np.nan,
            "amfm_phase_stability_label": "not_available",
        }

    fm_fill = fm.copy()
    am_fill = am.copy()
    idx = np.arange(n)
    fm_fill[~valid] = np.interp(idx[~valid], idx[valid], fm[valid])
    am_fill[~valid] = np.interp(idx[~valid], idx[valid], am[valid])

    try:
        fm_phase = np.angle(hilbert(fm_fill))
        am_phase = np.angle(hilbert(am_fill))
        phase_diff = _wrap_to_pi(am_phase - fm_phase)
        phase_diff = phase_diff[valid]
        complex_mean = np.nanmean(np.exp(1j * phase_diff))
        lag_rad = float(np.angle(complex_mean))
        plv = float(np.abs(complex_mean))
    except Exception:
        lag_rad = np.nan
        plv = np.nan

    if np.isfinite(plv):
        if plv >= 0.75:
            label = "strong_phase_locked"
        elif plv >= 0.50:
            label = "moderate_phase_locked"
        elif plv >= 0.25:
            label = "weak_phase_locked"
        else:
            label = "not_phase_locked"
    else:
        label = "not_available"

    return {
        "amfm_phase_lag_rad": lag_rad,
        "amfm_phase_lag_degrees": float(np.degrees(lag_rad)) if np.isfinite(lag_rad) else np.nan,
        "amfm_phase_locking_value": plv,
        "amfm_phase_stability_label": label,
    }


# -----------------------------------------------------------------------------
# Rolling-window rate/extent analysis
# -----------------------------------------------------------------------------

def compute_rolling_rate_extent_instability(
    times: np.ndarray,
    dynamic_rate_hz: np.ndarray,
    dynamic_extent_cents: np.ndarray,
    window_s: float = 0.50,
    step_s: float = 0.10,
    min_valid_fraction: float = 0.50,
    rate_delta_cap_ratio: float = 0.30,
    extent_delta_cap_ratio: float = 0.40,
    rate_cv_weight: float = 0.35,
    extent_cv_weight: float = 0.35,
    rate_delta_weight: float = 0.15,
    extent_delta_weight: float = 0.15,
    rate_cv_cap_percent: float = 20.0,
    extent_cv_cap_percent: float = 35.0,
) -> Dict[str, np.ndarray | float]:
    """
    Compute rolling-window stability of time-varying rate and extent.

    The returned instability index is scaled from 0 to 100. Higher values mean
    greater local instability. The consistency index is its inverse.
    """
    t = _as_float_array(times)
    rate = _as_float_array(dynamic_rate_hz)
    extent = _as_float_array(dynamic_extent_cents)
    n = min(t.size, rate.size, extent.size)
    if n < 5:
        empty = np.array([], dtype=float)
        return _empty_rolling_result(empty)

    t = t[:n]
    rate = rate[:n]
    extent = extent[:n]
    valid_time = np.isfinite(t)
    if np.sum(valid_time) < 5:
        empty = np.array([], dtype=float)
        return _empty_rolling_result(empty)

    t0 = float(np.nanmin(t[valid_time]))
    t1 = float(np.nanmax(t[valid_time]))
    duration = t1 - t0
    if duration <= 0:
        empty = np.array([], dtype=float)
        return _empty_rolling_result(empty)

    window_s = max(float(window_s), 0.05)
    step_s = max(float(step_s), 0.01)

    if duration < window_s:
        centers = np.array([t0 + 0.5 * duration], dtype=float)
        window_s = duration
    else:
        centers = np.arange(t0 + 0.5 * window_s, t1 - 0.5 * window_s + 1e-12, step_s)
        if centers.size == 0:
            centers = np.array([t0 + 0.5 * duration], dtype=float)
            window_s = duration

    r_mean: List[float] = []
    r_cv: List[float] = []
    e_mean: List[float] = []
    e_cv: List[float] = []

    for center in centers:
        start = center - 0.5 * window_s
        end = center + 0.5 * window_s
        mask = (t >= start) & (t <= end)
        n_expected = max(1, int(np.sum(mask)))
        valid = mask & np.isfinite(rate) & np.isfinite(extent)
        if np.sum(valid) < max(3, int(np.ceil(min_valid_fraction * n_expected))):
            r_mean.append(np.nan)
            r_cv.append(np.nan)
            e_mean.append(np.nan)
            e_cv.append(np.nan)
            continue

        rv = rate[valid]
        ev = extent[valid]
        r_mean.append(_safe_mean(rv))
        r_cv.append(_cv_percent(rv))
        e_mean.append(_safe_mean(ev))
        e_cv.append(_cv_percent(ev))

    r_mean_arr = np.asarray(r_mean, dtype=float)
    r_cv_arr = np.asarray(r_cv, dtype=float)
    e_mean_arr = np.asarray(e_mean, dtype=float)
    e_cv_arr = np.asarray(e_cv, dtype=float)

    rate_delta = np.full_like(r_mean_arr, np.nan)
    extent_delta = np.full_like(e_mean_arr, np.nan)
    if r_mean_arr.size >= 2:
        rate_delta[1:] = np.abs(np.diff(r_mean_arr))
    if e_mean_arr.size >= 2:
        extent_delta[1:] = np.abs(np.diff(e_mean_arr))

    rate_delta_ratio = np.full_like(rate_delta, np.nan)
    extent_delta_ratio = np.full_like(extent_delta, np.nan)
    valid_rm = np.isfinite(r_mean_arr) & (np.abs(r_mean_arr) > 1e-12)
    valid_em = np.isfinite(e_mean_arr) & (np.abs(e_mean_arr) > 1e-12)
    rate_delta_ratio[valid_rm] = rate_delta[valid_rm] / np.abs(r_mean_arr[valid_rm])
    extent_delta_ratio[valid_em] = extent_delta[valid_em] / np.abs(e_mean_arr[valid_em])

    # Normalize each term to 0-100 instability.
    r_cv_term = np.clip(r_cv_arr / max(rate_cv_cap_percent, 1e-12), 0, 1) * 100.0
    e_cv_term = np.clip(e_cv_arr / max(extent_cv_cap_percent, 1e-12), 0, 1) * 100.0
    r_delta_term = np.clip(rate_delta_ratio / max(rate_delta_cap_ratio, 1e-12), 0, 1) * 100.0
    e_delta_term = np.clip(extent_delta_ratio / max(extent_delta_cap_ratio, 1e-12), 0, 1) * 100.0

    # First window has no previous delta; use only CV terms there.
    instability = np.full_like(r_mean_arr, np.nan)
    weights = np.array([rate_cv_weight, extent_cv_weight, rate_delta_weight, extent_delta_weight], dtype=float)
    terms = np.vstack([r_cv_term, e_cv_term, r_delta_term, e_delta_term]).T
    for i, row in enumerate(terms):
        valid_terms = np.isfinite(row)
        if not np.any(valid_terms):
            continue
        w = weights[valid_terms]
        if np.sum(w) <= 0:
            instability[i] = np.nanmean(row[valid_terms])
        else:
            instability[i] = float(np.average(row[valid_terms], weights=w))

    consistency = 100.0 - np.clip(instability, 0.0, 100.0)
    mean_instability = _safe_mean(instability)
    peak_instability = float(np.nanmax(instability)) if np.any(np.isfinite(instability)) else np.nan
    mean_consistency = _safe_mean(consistency)

    return {
        "centers_s": centers,
        "rate_mean_hz": r_mean_arr,
        "rate_cv_percent": r_cv_arr,
        "extent_mean_cents": e_mean_arr,
        "extent_cv_percent": e_cv_arr,
        "rate_delta_abs_hz": rate_delta,
        "extent_delta_abs_cents": extent_delta,
        "instability_index": instability,
        "consistency_index": consistency,
        "mean_instability_index": mean_instability,
        "peak_instability_index": peak_instability,
        "mean_consistency_index": mean_consistency,
        "rate_drift_hz_per_s": _safe_polyfit_slope(centers, r_mean_arr),
        "extent_drift_cents_per_s": _safe_polyfit_slope(centers, e_mean_arr),
    }


def _empty_rolling_result(empty: np.ndarray) -> Dict[str, np.ndarray | float]:
    return {
        "centers_s": empty,
        "rate_mean_hz": empty,
        "rate_cv_percent": empty,
        "extent_mean_cents": empty,
        "extent_cv_percent": empty,
        "rate_delta_abs_hz": empty,
        "extent_delta_abs_cents": empty,
        "instability_index": empty,
        "consistency_index": empty,
        "mean_instability_index": np.nan,
        "peak_instability_index": np.nan,
        "mean_consistency_index": np.nan,
        "rate_drift_hz_per_s": np.nan,
        "extent_drift_cents_per_s": np.nan,
    }

def compute_rolling_upper_lower_excursion(
    times: np.ndarray,
    vibrato_component_cents: np.ndarray,
    window_s: float = 0.50,
    step_s: float = 0.10,
    min_valid_fraction: float = 0.50,
) -> Dict[str, np.ndarray]:
    """
    Compute rolling upper/lower excursion balance around the de-drifted
    vibrato midline.

    This is intentionally different from dynamic_extent_cents:
    - dynamic_extent_cents is a continuous envelope magnitude;
    - this function asks whether the vibrato component tends to move more
      above or below the local zero/midline.
    """
    t = _as_float_array(times)
    x = _as_float_array(vibrato_component_cents)

    n = min(t.size, x.size)
    if n < 5:
        empty = np.array([], dtype=float)
        return {
            "centers_s": empty,
            "upper_mean_cents": empty,
            "lower_mean_cents": empty,
            "asymmetry_percent": empty,
        }

    t = t[:n]
    x = x[:n]

    valid_time = np.isfinite(t)
    if np.sum(valid_time) < 5:
        empty = np.array([], dtype=float)
        return {
            "centers_s": empty,
            "upper_mean_cents": empty,
            "lower_mean_cents": empty,
            "asymmetry_percent": empty,
        }

    t0 = float(np.nanmin(t[valid_time]))
    t1 = float(np.nanmax(t[valid_time]))
    duration = t1 - t0

    if duration <= 0:
        empty = np.array([], dtype=float)
        return {
            "centers_s": empty,
            "upper_mean_cents": empty,
            "lower_mean_cents": empty,
            "asymmetry_percent": empty,
        }

    window_s = max(float(window_s), 0.05)
    step_s = max(float(step_s), 0.01)

    if duration < window_s:
        centers = np.array([t0 + 0.5 * duration], dtype=float)
        window_s = duration
    else:
        centers = np.arange(t0 + 0.5 * window_s, t1 - 0.5 * window_s + 1e-12, step_s)
        if centers.size == 0:
            centers = np.array([t0 + 0.5 * duration], dtype=float)
            window_s = duration

    upper_list: List[float] = []
    lower_list: List[float] = []
    asym_list: List[float] = []

    for center in centers:
        start = center - 0.5 * window_s
        end = center + 0.5 * window_s

        mask = (t >= start) & (t <= end)
        n_expected = max(1, int(np.sum(mask)))
        valid = mask & np.isfinite(x)

        if np.sum(valid) < max(3, int(np.ceil(min_valid_fraction * n_expected))):
            upper_list.append(np.nan)
            lower_list.append(np.nan)
            asym_list.append(np.nan)
            continue

        xv = x[valid]

        # Prefer local extrema when possible.
        if find_peaks is not None and xv.size >= 8:
            prom = max(1.0, 0.08 * np.nanpercentile(np.abs(xv), 95))
            peaks, _ = find_peaks(xv, prominence=prom)
            troughs, _ = find_peaks(-xv, prominence=prom)

            upper_vals = xv[peaks]
            lower_vals = np.abs(xv[troughs])

            upper_vals = upper_vals[np.isfinite(upper_vals) & (upper_vals > 0)]
            lower_vals = lower_vals[np.isfinite(lower_vals) & (lower_vals > 0)]

            if upper_vals.size == 0:
                upper_vals = xv[xv > 0]
            if lower_vals.size == 0:
                lower_vals = np.abs(xv[xv < 0])
        else:
            upper_vals = xv[xv > 0]
            lower_vals = np.abs(xv[xv < 0])

        upper = float(np.nanmean(upper_vals)) if upper_vals.size else np.nan
        lower = float(np.nanmean(lower_vals)) if lower_vals.size else np.nan

        if np.isfinite(upper) and np.isfinite(lower) and (upper + lower) > 0:
            asym = float(100.0 * (upper - lower) / (upper + lower))
        else:
            asym = np.nan

        upper_list.append(upper)
        lower_list.append(lower)
        asym_list.append(asym)

    return {
        "centers_s": centers,
        "upper_mean_cents": np.asarray(upper_list, dtype=float),
        "lower_mean_cents": np.asarray(lower_list, dtype=float),
        "asymmetry_percent": np.asarray(asym_list, dtype=float),
    }


def _apply_fragmentation_consistency_cap(
    integrated_index: float,
    fragmentation_index: float,
    stability_index: float,
    rolling_mean_instability: float,
    excerpt_kind: str,
    options: Dict[str, float | str | bool],
) -> Tuple[float, str]:
    """
    Apply a conservative consistency cap to the integrated score.

    Important:
    This does NOT mean that the singer failed to produce a vibrato onset.
    It only means that the selected acoustic excerpt should not receive a
    high integrated-regularity label when dynamic fragmentation or instability
    is high.
    """
    if not np.isfinite(integrated_index):
        return integrated_index, ""

    frag_soft = float(options["fragmentation_soft_cap_threshold"])
    frag_hard = float(options["fragmentation_hard_cap_threshold"])
    low_stability = float(options["low_dynamic_stability_threshold"])
    high_rolling = float(options["high_rolling_instability_threshold"])
    hard_cap = float(options["fragmented_low_stability_cap"])
    soft_cap = float(options["transition_rich_cap"])

    excerpt = str(excerpt_kind or "").lower()
    candidate_caps: List[Tuple[float, str]] = []

    if (
        np.isfinite(fragmentation_index)
        and fragmentation_index >= frag_hard
        and np.isfinite(stability_index)
        and stability_index < low_stability
    ):
        candidate_caps.append((
            hard_cap,
            "Integrated score capped because the selected acoustic excerpt combines high fragmentation with low dynamic stability."
        ))

    if (
        np.isfinite(fragmentation_index)
        and fragmentation_index >= frag_soft
        and np.isfinite(rolling_mean_instability)
        and rolling_mean_instability >= high_rolling
    ):
        candidate_caps.append((
            soft_cap,
            "Integrated score capped because the selected acoustic excerpt is transition-rich and rolling rate/extent instability is high."
        ))

    if (
        "fragment" in excerpt
        and np.isfinite(stability_index)
        and stability_index < low_stability
    ):
        candidate_caps.append((
            hard_cap,
            "Integrated score capped because the selected ROI was classified as fragmented with low dynamic stability."
        ))

    if not candidate_caps:
        return integrated_index, ""

    cap_value, reason = min(candidate_caps, key=lambda item: item[0])
    if integrated_index > cap_value:
        return float(cap_value), reason

    return integrated_index, ""


# -----------------------------------------------------------------------------
# Main integrated analysis
# -----------------------------------------------------------------------------

def analyze_integrated_vibrato_regularity(
    dynamics_result: Any,
    regularity_result: Optional[Any] = None,
    options: Optional[Dict[str, float | str | bool]] = None,
) -> IntegratedRegularityResult:
    """Compute the integrated regularity layer from dynamics + regularity outputs."""
    opts = dict(INTEGRATED_REGULARITY_DEFAULTS)
    if options:
        opts.update(options)

    # Extract dynamics time series.
    t = _get_array(dynamics_result, "times_uniform")
    n = t.size
    rate = _get_array(dynamics_result, "dynamic_rate_hz", default_len=n)
    extent = _get_array(dynamics_result, "dynamic_extent_cents", default_len=n)
    vibrato_component = _get_array(dynamics_result, "vibrato_component_cents", default_len=n)
    stability_score = _get_array(dynamics_result, "stability_score", default_len=n)
    stable_mask = _as_bool_array(getattr(dynamics_result, "stable_mask", np.zeros(n, dtype=bool)), n=n)
    amplitude_component = getattr(dynamics_result, "amplitude_component_db", None)
    if amplitude_component is not None:
        amplitude_component_arr = _get_fixed_length(_as_float_array(amplitude_component), n)
    else:
        amplitude_component_arr = None

    duration_s = float(t[-1] - t[0]) if n >= 2 and np.isfinite(t[-1] - t[0]) else np.nan
    excerpt_kind = _get_str(dynamics_result, "excerpt_kind", "uncertain")

    # Phase-sensitive metrics: prefer what the updated dynamics module exports.
    phase = getattr(dynamics_result, "vibrato_phase_rad", None)
    phase_wrapped = getattr(dynamics_result, "vibrato_phase_wrapped_rad", None)
    if phase is not None:
        phase_arr = _get_fixed_length(_as_float_array(phase), n)
    else:
        phase_arr = None
    if phase_wrapped is not None:
        phase_wrapped_arr = _get_fixed_length(_as_float_array(phase_wrapped), n)
    else:
        phase_wrapped_arr = None

    initial_phase_rad = _get_float(dynamics_result, "initial_phase_rad")
    initial_phase_degrees = _get_float(dynamics_result, "initial_phase_degrees")
    initial_polarity = _get_str(dynamics_result, "initial_polarity", "not_available")
    phase_continuity_index = _get_float(dynamics_result, "phase_continuity_index")
    phase_slip_count_float = _get_float(dynamics_result, "phase_slip_count", 0.0)
    phase_slip_count = int(phase_slip_count_float) if np.isfinite(phase_slip_count_float) else 0
    phase_slip_rate_per_s = _get_float(dynamics_result, "phase_slip_rate_per_s")
    phase_slip_fraction = _get_float(dynamics_result, "phase_slip_fraction")

    if (
        phase_arr is None
        or not np.any(np.isfinite(phase_arr))
        or not np.isfinite(phase_continuity_index)
        or initial_polarity == "not_available"
    ):
        fallback_phase = _phase_metrics_from_signal(
            times=t,
            vibrato_component=vibrato_component,
            dynamic_rate=rate,
            stable_mask=stable_mask,
            phase_slip_fraction_cap=float(opts["phase_slip_fraction_cap"]),
        )
        if phase_arr is None or not np.any(np.isfinite(phase_arr)):
            phase_arr = fallback_phase.get("phase")  # type: ignore[assignment]
        if phase_wrapped_arr is None:
            phase_wrapped_arr = fallback_phase.get("phase_wrapped")  # type: ignore[assignment]
        if not np.isfinite(initial_phase_rad):
            initial_phase_rad = _finite_or_nan(fallback_phase.get("initial_phase_rad", np.nan))
        if not np.isfinite(initial_phase_degrees):
            initial_phase_degrees = _finite_or_nan(fallback_phase.get("initial_phase_degrees", np.nan))
        if initial_polarity == "not_available":
            initial_polarity = str(fallback_phase.get("initial_polarity", "not_available"))
        if not np.isfinite(phase_continuity_index):
            phase_continuity_index = _finite_or_nan(fallback_phase.get("phase_continuity_index", np.nan))
        if phase_slip_count == 0:
            phase_slip_count = int(fallback_phase.get("phase_slip_count", 0))
        if not np.isfinite(phase_slip_rate_per_s):
            phase_slip_rate_per_s = _finite_or_nan(fallback_phase.get("phase_slip_rate_per_s", np.nan))
        if not np.isfinite(phase_slip_fraction):
            phase_slip_fraction = _finite_or_nan(fallback_phase.get("phase_slip_fraction", np.nan))

    # Excursion symmetry: prefer dynamics_result, fallback to component analysis.
    upper_excursion = _get_float(dynamics_result, "upper_excursion_mean_cents")
    lower_excursion = _get_float(dynamics_result, "lower_excursion_mean_cents")
    asymmetry_percent = _get_float(dynamics_result, "excursion_asymmetry_percent")
    balance_label = _get_str(dynamics_result, "excursion_balance_label", "not_available")
    if not (np.isfinite(upper_excursion) and np.isfinite(lower_excursion) and np.isfinite(asymmetry_percent)):
        excursion_fallback = _excursion_metrics_from_signal(
            vibrato_component=vibrato_component,
            stable_mask=stable_mask,
            asymmetry_threshold_percent=10.0,
        )
        if not np.isfinite(upper_excursion):
            upper_excursion = _finite_or_nan(excursion_fallback.get("upper_excursion_mean_cents", np.nan))
        if not np.isfinite(lower_excursion):
            lower_excursion = _finite_or_nan(excursion_fallback.get("lower_excursion_mean_cents", np.nan))
        if not np.isfinite(asymmetry_percent):
            asymmetry_percent = _finite_or_nan(excursion_fallback.get("excursion_asymmetry_percent", np.nan))
        if balance_label == "not_available":
            balance_label = str(excursion_fallback.get("excursion_balance_label", "not_available"))

    # AM/FM phase metrics: prefer dynamics_result, fallback to components.
    amfm_phase_lag_rad = _get_float(dynamics_result, "amfm_phase_lag_rad")
    amfm_phase_lag_degrees = _get_float(dynamics_result, "amfm_phase_lag_degrees")
    amfm_plv = _get_float(dynamics_result, "amfm_phase_locking_value")
    amfm_phase_label = _get_str(dynamics_result, "amfm_phase_stability_label", "not_available")
    if not np.isfinite(amfm_plv):
        amfm_fallback = _amfm_phase_metrics_from_components(vibrato_component, amplitude_component_arr)
        amfm_phase_lag_rad = _finite_or_nan(amfm_fallback.get("amfm_phase_lag_rad", np.nan))
        amfm_phase_lag_degrees = _finite_or_nan(amfm_fallback.get("amfm_phase_lag_degrees", np.nan))
        amfm_plv = _finite_or_nan(amfm_fallback.get("amfm_phase_locking_value", np.nan))
        amfm_phase_label = str(amfm_fallback.get("amfm_phase_stability_label", "not_available"))

    # Rolling window analysis.
    rolling = compute_rolling_rate_extent_instability(
        times=t,
        dynamic_rate_hz=rate,
        dynamic_extent_cents=extent,
        window_s=float(opts["rolling_window_s"]),
        step_s=float(opts["rolling_step_s"]),
        min_valid_fraction=float(opts["rolling_min_valid_fraction"]),
        rate_delta_cap_ratio=float(opts["rolling_rate_delta_cap_ratio"]),
        extent_delta_cap_ratio=float(opts["rolling_extent_delta_cap_ratio"]),
        rate_cv_weight=float(opts["rolling_rate_cv_weight"]),
        extent_cv_weight=float(opts["rolling_extent_cv_weight"]),
        rate_delta_weight=float(opts["rolling_rate_delta_weight"]),
        extent_delta_weight=float(opts["rolling_extent_delta_weight"]),
        rate_cv_cap_percent=float(opts["rate_cv_cap_percent"]),
        extent_cv_cap_percent=float(opts["extent_cv_cap_percent"]),
    )

    # Rolling upper/lower excursion balance.
    excursion_ts = compute_rolling_upper_lower_excursion(
        times=t,
        vibrato_component_cents=vibrato_component,
        window_s=float(opts["excursion_window_s"]),
        step_s=float(opts["excursion_step_s"]),
        min_valid_fraction=float(opts["excursion_min_valid_fraction"]),
    )

    # Scalar dynamics components.
    stability_index = _get_float(dynamics_result, "stability_index")
    fragmentation_index = _get_float(dynamics_result, "fragmentation_index")
    stable_mean_rate = _get_float(dynamics_result, "stable_mean_rate_hz")
    stable_mean_extent = _get_float(dynamics_result, "stable_mean_extent_cents")
    stable_cv_rate = _get_float(dynamics_result, "stable_cv_rate_percent")
    stable_cv_extent = _get_float(dynamics_result, "stable_cv_extent_percent")
    stable_cv_rfc = _get_float(dynamics_result, "stable_cv_rfc_percent")
    stable_rfc_symmetry = _get_float(dynamics_result, "stable_rfc_symmetry_percent")

    # Nonlinear regularity components.
    nonlinear_index = np.nan
    sample_entropy = np.nan
    determinism = np.nan
    line_length = np.nan
    nonlinear_cv_rate = np.nan
    nonlinear_cv_extent = np.nan
    nonlinear_jitter = np.nan
    nonlinear_shimmer = np.nan

    if regularity_result is not None:
        nonlinear_index = _get_float(regularity_result, "regularity_index")
        sample_entropy = _get_float(regularity_result, "sample_entropy")
        determinism = _get_float(regularity_result, "determinism")
        line_length = _get_float(regularity_result, "line_length")
        nonlinear_cv_rate = _get_float(regularity_result, "cv_rate_percent")
        nonlinear_cv_extent = _get_float(regularity_result, "cv_extent_percent")
        nonlinear_jitter = _get_float(regularity_result, "jitter_local_percent")
        nonlinear_shimmer = _get_float(regularity_result, "shimmer_local_percent")

    # Component scores.
    dynamic_stability_component = stability_index if np.isfinite(stability_index) else np.nan

    nonlinear_component = nonlinear_index if np.isfinite(nonlinear_index) else np.nan

    # Phase-slip continuity component.
    #
    # IMPORTANT CORRECTION:
    # In vibrato_dynamics.py, phase_continuity_index / phase_slip_continuity_index
    # is already exported on a 0-100 scale. The previous implementation passed
    # this value through _score_direct_01(), which expects a 0-1 value and clips
    # anything above 1.0 to 100. This saturated the Core FM phase-slip component.
    #
    # Correct behavior:
    # - if the available phase index is already 0-100, clip it directly to 0-100;
    # - if an older/fallback source provides 0-1, convert it to 0-100;
    # - if no phase index is available, recompute the component from
    #   phase_slip_fraction using phase_slip_fraction_cap.
    if np.isfinite(phase_continuity_index):
        phase_value = float(phase_continuity_index)
        if abs(phase_value) <= 1.0:
            phase_component = _score_direct_01(phase_value)
        else:
            phase_component = float(np.clip(phase_value, 0.0, 100.0))
    elif np.isfinite(phase_slip_fraction):
        phase_component = _score_inverse(
            phase_slip_fraction,
            float(opts["phase_slip_fraction_cap"]),
        )
    else:
        phase_component = np.nan

    excursion_component = _score_inverse(asymmetry_percent, float(opts["asymmetry_cap_percent"]))

    amfm_component = _score_direct_01(amfm_plv)

    rolling_consistency_component = _finite_or_nan(rolling.get("mean_consistency_index", np.nan))

    # ------------------------------------------------------------
    # Split integrated scoring into:
    # 1) Core FM Regularity
    # 2) Extended Vibrato Organization
    # ------------------------------------------------------------

    rolling_mean_instability = _finite_or_nan(rolling.get("mean_instability_index", np.nan))

    # Core FM Regularity:
    # This excludes excursion balance and AM/FM coupling.
    # It is the safest index for "frequency-modulation regularity".
    core_components = {
        "dynamic_stability": dynamic_stability_component,
        "nonlinear_regularity": nonlinear_component,
        "phase_slip_continuity": phase_component,
        "rolling_consistency": rolling_consistency_component,
    }

    # Core FM weights selected for the VibratoScope 2.0 release after
    # synthetic validation and real-audio sanity checks. This intermediate
    # weighting keeps rolling consistency as the strongest contributor, but
    # avoids letting one component dominate the index too strongly.
    core_weights = {
        "dynamic_stability": 0.25,
        "nonlinear_regularity": 0.20,
        "phase_slip_continuity": 0.10,
        "rolling_consistency": 0.45,
    }

    core_fm_uncapped_index, core_effective_weights = _weighted_mean_available(
        core_components,
        core_weights,
    )

    core_fm_index, core_score_adjustment_note = _apply_fragmentation_consistency_cap(
        integrated_index=core_fm_uncapped_index,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        rolling_mean_instability=rolling_mean_instability,
        excerpt_kind=excerpt_kind,
        options=opts,
    )

    core_fm_label = _label_integrated_regularity(core_fm_index)

    # Extended Vibrato Organization:
    # This keeps the previous broader logic, including excursion balance
    # and observed AM/FM phase locking.
    extended_components = {
        "dynamic_stability": dynamic_stability_component,
        "nonlinear_regularity": nonlinear_component,
        "phase_slip_continuity": phase_component,
        "excursion_balance": excursion_component,
        "amfm_phase_locking": amfm_component,
        "rolling_consistency": rolling_consistency_component,
    }

    extended_weights = {
        "dynamic_stability": float(opts["weight_dynamic_stability"]),
        "nonlinear_regularity": float(opts["weight_nonlinear_regularity"]),
        "phase_slip_continuity": float(opts["weight_phase_continuity"]),
        "excursion_balance": float(opts["weight_excursion_balance"]),
        "amfm_phase_locking": float(opts["weight_amfm_phase_locking"]),
        "rolling_consistency": float(opts["weight_rolling_consistency"]),
    }

    extended_uncapped_index, effective_weights = _weighted_mean_available(
        extended_components,
        extended_weights,
    )

    extended_index, score_adjustment_note = _apply_fragmentation_consistency_cap(
        integrated_index=extended_uncapped_index,
        fragmentation_index=fragmentation_index,
        stability_index=stability_index,
        rolling_mean_instability=rolling_mean_instability,
        excerpt_kind=excerpt_kind,
        options=opts,
    )

    extended_label = _label_integrated_regularity(extended_index)

    # Backward-compatible aliases:
    # The old integrated fields remain available and now mirror the extended score.
    integrated_uncapped_index = extended_uncapped_index
    integrated_index = extended_index
    integrated_label = extended_label
    reliability_label, reliability_notes = _estimate_reliability(
        duration_s=duration_s,
        n_valid=int(np.sum(np.isfinite(rate) & np.isfinite(extent))),
        has_stable=bool(np.any(stable_mask)),
        has_nonlinear=bool(np.isfinite(nonlinear_index)),
        options=opts,
    )

    notes = _build_notes(
        effective_weights=effective_weights,
        regularity_result=regularity_result,
        amfm_plv=amfm_plv,
        amplitude_component_available=amplitude_component_arr is not None,
    )

    if score_adjustment_note:
        notes.append(score_adjustment_note)
        notes.append(
            "This adjustment concerns the selected acoustic ROI only. It should not be interpreted as proof that the complete sung syllable or note lacked a produced vibrato onset."
        )

    notes.extend(reliability_notes)

    feedback_lines = _build_feedback_lines(
        integrated_index=integrated_index,
        integrated_label=integrated_label,
        stability_index=stability_index,
        nonlinear_index=nonlinear_index,
        phase_component=phase_component,
        asymmetry_percent=asymmetry_percent,
        balance_label=balance_label,
        amfm_plv=amfm_plv,
        rolling_mean_instability=rolling_mean_instability,
        initial_polarity=initial_polarity,
        reliability_label=reliability_label,
    )

    if score_adjustment_note:
        feedback_lines.append(
            "The integrated label was kept conservative because the selected ROI shows dynamic fragmentation or transition-rich behavior."
        )

    return IntegratedRegularityResult(
        duration_s=duration_s,
        excerpt_kind=excerpt_kind,
        reliability_label=reliability_label,

        # Backward-compatible integrated score:
        # Mirrors Extended Vibrato Organization.
        integrated_label=integrated_label,
        integrated_regularity_index=integrated_index,
        integrated_uncapped_index=integrated_uncapped_index,
        integrated_score_adjustment_note=score_adjustment_note,

        # New split scores
        core_fm_regularity_index=core_fm_index,
        core_fm_uncapped_index=core_fm_uncapped_index,
        core_fm_label=core_fm_label,
        core_fm_score_adjustment_note=core_score_adjustment_note,

        extended_vibrato_organization_index=extended_index,
        extended_vibrato_organization_uncapped_index=extended_uncapped_index,
        extended_vibrato_organization_label=extended_label,
        extended_vibrato_organization_score_adjustment_note=score_adjustment_note,
        dynamic_stability_component=dynamic_stability_component,
        nonlinear_regularity_component=nonlinear_component,
        phase_continuity_component=phase_component,
        excursion_balance_component=excursion_component,
        amfm_phase_locking_component=amfm_component,
        rolling_consistency_component=rolling_consistency_component,
        stability_index=stability_index,
        fragmentation_index=fragmentation_index,
        stable_mean_rate_hz=stable_mean_rate,
        stable_mean_extent_cents=stable_mean_extent,
        stable_cv_rate_percent=stable_cv_rate,
        stable_cv_extent_percent=stable_cv_extent,
        stable_cv_rfc_percent=stable_cv_rfc,
        stable_rfc_symmetry_percent=stable_rfc_symmetry,
        initial_polarity=initial_polarity,
        initial_phase_rad=initial_phase_rad,
        initial_phase_degrees=initial_phase_degrees,
        phase_continuity_index=phase_continuity_index,
        phase_slip_count=phase_slip_count,
        phase_slip_rate_per_s=phase_slip_rate_per_s,
        phase_slip_fraction=phase_slip_fraction,
        upper_excursion_mean_cents=upper_excursion,
        lower_excursion_mean_cents=lower_excursion,
        excursion_asymmetry_percent=asymmetry_percent,
        excursion_balance_label=balance_label,
        amplitude_coupling_r=_get_float(dynamics_result, "amplitude_coupling_r"),
        amplitude_coupling_lag_s=_get_float(dynamics_result, "amplitude_coupling_lag_s"),
        amplitude_coupling_label=_get_str(dynamics_result, "amplitude_coupling_label", "not_available"),
        amfm_phase_lag_rad=amfm_phase_lag_rad,
        amfm_phase_lag_degrees=amfm_phase_lag_degrees,
        amfm_phase_locking_value=amfm_plv,
        amfm_phase_stability_label=amfm_phase_label,
        nonlinear_regular_index=nonlinear_index,
        sample_entropy=sample_entropy,
        determinism=determinism,
        line_length=line_length,
        nonlinear_cv_rate_percent=nonlinear_cv_rate,
        nonlinear_cv_extent_percent=nonlinear_cv_extent,
        nonlinear_jitter_local_percent=nonlinear_jitter,
        nonlinear_shimmer_local_percent=nonlinear_shimmer,
        rolling_mean_instability_index=_finite_or_nan(rolling.get("mean_instability_index", np.nan)),
        rolling_peak_instability_index=_finite_or_nan(rolling.get("peak_instability_index", np.nan)),
        rolling_mean_consistency_index=_finite_or_nan(rolling.get("mean_consistency_index", np.nan)),
        rolling_rate_drift_hz_per_s=_finite_or_nan(rolling.get("rate_drift_hz_per_s", np.nan)),
        rolling_extent_drift_cents_per_s=_finite_or_nan(rolling.get("extent_drift_cents_per_s", np.nan)),
        rolling_window_s=float(opts["rolling_window_s"]),
        rolling_step_s=float(opts["rolling_step_s"]),
        times_uniform=t,
        dynamic_rate_hz=rate,
        dynamic_extent_cents=extent,
        stability_score=stability_score,
        stable_mask=stable_mask,
        vibrato_component_cents=vibrato_component,
        vibrato_phase_rad=phase_arr if isinstance(phase_arr, np.ndarray) else None,
        amplitude_component_db=amplitude_component_arr,
        excursion_centers_s=np.asarray(excursion_ts["centers_s"], dtype=float),
        upper_excursion_series_cents=np.asarray(excursion_ts["upper_mean_cents"], dtype=float),
        lower_excursion_series_cents=np.asarray(excursion_ts["lower_mean_cents"], dtype=float),
        excursion_asymmetry_series_percent=np.asarray(excursion_ts["asymmetry_percent"], dtype=float),
        rolling_centers_s=np.asarray(rolling["centers_s"], dtype=float),
        rolling_rate_mean_hz=np.asarray(rolling["rate_mean_hz"], dtype=float),
        rolling_rate_cv_percent=np.asarray(rolling["rate_cv_percent"], dtype=float),
        rolling_extent_mean_cents=np.asarray(rolling["extent_mean_cents"], dtype=float),
        rolling_extent_cv_percent=np.asarray(rolling["extent_cv_percent"], dtype=float),
        rolling_rate_delta_abs_hz=np.asarray(rolling["rate_delta_abs_hz"], dtype=float),
        rolling_extent_delta_abs_cents=np.asarray(rolling["extent_delta_abs_cents"], dtype=float),
        rolling_instability_index=np.asarray(rolling["instability_index"], dtype=float),
        rolling_consistency_index=np.asarray(rolling["consistency_index"], dtype=float),
        notes=notes,
        feedback_lines=feedback_lines,
    )


def _label_integrated_regularity(index: float) -> str:
    if not np.isfinite(index):
        return "insufficient_data"
    if index >= 85:
        return "high_integrated_regularity"
    if index >= 70:
        return "moderately_high_integrated_regularity"
    if index >= 55:
        return "moderate_integrated_regularity"
    if index >= 40:
        return "low_to_moderate_integrated_regularity"
    return "low_integrated_regularity"


def _estimate_reliability(
    duration_s: float,
    n_valid: int,
    has_stable: bool,
    has_nonlinear: bool,
    options: Dict[str, float | str | bool],
) -> Tuple[str, List[str]]:
    notes: List[str] = []
    high_dur = float(options["min_duration_for_high_reliability_s"])
    mod_dur = float(options["min_duration_for_moderate_reliability_s"])
    high_n = int(float(options["min_valid_samples_for_high_reliability"]))
    mod_n = int(float(options["min_valid_samples_for_moderate_reliability"]))

    if not np.isfinite(duration_s) or duration_s <= 0 or n_valid < 5:
        return "very_low", ["Extended vibrato organization has very low reliability because the time series is too short or invalid."]

    score = 0
    if duration_s >= high_dur:
        score += 2
    elif duration_s >= mod_dur:
        score += 1
    else:
        notes.append("The selected region is short, so onset/offset and rolling-window interpretation should be cautious.")

    if n_valid >= high_n:
        score += 2
    elif n_valid >= mod_n:
        score += 1
    else:
        notes.append("The number of valid dynamic rate/extent samples is limited.")

    if has_stable:
        score += 1
    else:
        notes.append("No clear stable vibrato interval was detected.")

    if has_nonlinear:
        score += 1
    else:
        notes.append("No nonlinear regularity result was provided; the integrated index redistributed that weight.")

    if score >= 5:
        return "high", notes
    if score >= 3:
        return "moderate", notes
    if score >= 1:
        return "low", notes
    return "very_low", notes


def _build_notes(
    effective_weights: Dict[str, float],
    regularity_result: Optional[Any],
    amfm_plv: float,
    amplitude_component_available: bool,
) -> List[str]:
    notes: List[str] = []
    if effective_weights:
        parts = [f"{key}={weight:.2f}" for key, weight in effective_weights.items()]
        notes.append("Effective integrated-index weights: " + ", ".join(parts))
    if regularity_result is None:
        notes.append("Nonlinear regularity was not supplied and was not included in the integrated score.")
    if not amplitude_component_available:
        notes.append("AM/FM phase locking was not available because no amplitude modulation component was supplied.")
    elif not np.isfinite(amfm_plv):
        notes.append("AM/FM phase locking could not be estimated from the available components.")
    return notes


def _build_feedback_lines(
    integrated_index: float,
    integrated_label: str,
    stability_index: float,
    nonlinear_index: float,
    phase_component: float,
    asymmetry_percent: float,
    balance_label: str,
    amfm_plv: float,
    rolling_mean_instability: float,
    initial_polarity: str,
    reliability_label: str,
) -> List[str]:
    lines: List[str] = []

    if np.isfinite(integrated_index):
        if integrated_index >= 85:
            lines.append("The vibrato shows a highly organized extended vibrato organization profile.")
        elif integrated_index >= 70:
            lines.append("The vibrato shows a generally organized profile with some local variability.")
        elif integrated_index >= 55:
            lines.append("The vibrato shows moderate regularity, with at least one relevant source of instability.")
        else:
            lines.append("The vibrato shows limited extended vibrato organization in this selection.")
    else:
        lines.append("The extended vibrato organization index could not be computed reliably.")

    if np.isfinite(stability_index) and stability_index < 55:
        lines.append("Dynamic rate/extent stability appears to be one of the weaker components.")
    if np.isfinite(nonlinear_index) and nonlinear_index < 55:
        lines.append("The nonlinear regularity layer suggests reduced predictability or recurrence.")
    if np.isfinite(phase_component) and phase_component < 60:
        lines.append("The phase-slip continuity component suggests possible cycle-organization instability.")
    if np.isfinite(asymmetry_percent):
        if abs(asymmetry_percent) > 20:
            lines.append(f"The vibrato excursions are asymmetric around the midline ({balance_label}).")
        else:
            lines.append("The upper and lower vibrato excursions are relatively balanced.")
    if np.isfinite(amfm_plv):
        if amfm_plv >= 0.70:
            lines.append("FM and AM components show strong phase locking.")
        elif amfm_plv >= 0.40:
            lines.append("FM and AM components show moderate phase locking.")
        else:
            lines.append("FM and AM components do not show strong phase locking.")
    if np.isfinite(rolling_mean_instability) and rolling_mean_instability > 45:
        lines.append("Rolling-window analysis shows notable local rate/extent instability.")
    if initial_polarity in {"upward", "downward"}:
        lines.append(f"The first clear vibrato movement was classified as {initial_polarity}.")
    if reliability_label in {"low", "very_low"}:
        lines.append("Interpretation should be cautious because reliability is limited for this selection.")

    return lines


# -----------------------------------------------------------------------------
# Export helpers
# -----------------------------------------------------------------------------

def integrated_regularity_result_to_dict(result: IntegratedRegularityResult) -> Dict[str, float | str | int]:
    """Flatten an IntegratedRegularityResult into a CSV-friendly dictionary."""
    return {
        "Integrated_Duration_s": result.duration_s,
        "Integrated_ExcerptKind": result.excerpt_kind,
        "Integrated_ReliabilityLabel": result.reliability_label,
        "Integrated_Label": result.integrated_label,
        "Integrated_RegularityIndex": result.integrated_regularity_index,
        "Integrated_UncappedRegularityIndex": result.integrated_uncapped_index,
        "Integrated_ScoreAdjustmentNote": result.integrated_score_adjustment_note,
        "Integrated_CoreFMRegularityIndex": result.core_fm_regularity_index,
        "Integrated_CoreFMUncappedIndex": result.core_fm_uncapped_index,
        "Integrated_CoreFMLabel": result.core_fm_label,
        "Integrated_CoreFMScoreAdjustmentNote": result.core_fm_score_adjustment_note,

        "Integrated_ExtendedVibratoOrganizationIndex": result.extended_vibrato_organization_index,
        "Integrated_ExtendedVibratoOrganizationUncappedIndex": result.extended_vibrato_organization_uncapped_index,
        "Integrated_ExtendedVibratoOrganizationLabel": result.extended_vibrato_organization_label,
        "Integrated_ExtendedVibratoOrganizationScoreAdjustmentNote": result.extended_vibrato_organization_score_adjustment_note,
        "Integrated_Component_DynamicStability": result.dynamic_stability_component,
        "Integrated_Component_NonlinearRegularity": result.nonlinear_regularity_component,
        "Integrated_Component_PhaseContinuity": result.phase_continuity_component,
        "Integrated_Component_PhaseSlipContinuity": result.phase_continuity_component,
        "Integrated_Component_ExcursionBalance": result.excursion_balance_component,
        "Integrated_Component_AMFMPhaseLocking": result.amfm_phase_locking_component,
        "Integrated_Component_RollingConsistency": result.rolling_consistency_component,
        "Integrated_StabilityIndex": result.stability_index,
        "Integrated_FragmentationIndex": result.fragmentation_index,
        "Integrated_StableMeanRate_Hz": result.stable_mean_rate_hz,
        "Integrated_StableMeanExtent_cents": result.stable_mean_extent_cents,
        "Integrated_StableCVRate_%": result.stable_cv_rate_percent,
        "Integrated_StableCVExtent_%": result.stable_cv_extent_percent,
        "Integrated_StableCVRFC_%": result.stable_cv_rfc_percent,
        "Integrated_StableRFCSymmetry_%": result.stable_rfc_symmetry_percent,
        "Integrated_InitialPolarity": result.initial_polarity,
        "Integrated_InitialPhase_rad": result.initial_phase_rad,
        "Integrated_InitialPhase_degrees": result.initial_phase_degrees,
        "Integrated_PhaseContinuityIndex": result.phase_continuity_index,
        "Integrated_PhaseSlipContinuityIndex": result.phase_continuity_index,
        "Integrated_PhaseSlipCount": result.phase_slip_count,
        "Integrated_PhaseSlipRate_per_s": result.phase_slip_rate_per_s,
        "Integrated_PhaseSlipFraction": result.phase_slip_fraction,
        "Integrated_UpperExcursionMean_cents": result.upper_excursion_mean_cents,
        "Integrated_LowerExcursionMean_cents": result.lower_excursion_mean_cents,
        "Integrated_ExcursionAsymmetry_%": result.excursion_asymmetry_percent,
        "Integrated_ExcursionBalanceLabel": result.excursion_balance_label,
        "Integrated_AmplitudeCoupling_r": result.amplitude_coupling_r,
        "Integrated_AmplitudeCouplingLag_s": result.amplitude_coupling_lag_s,
        "Integrated_AmplitudeCouplingLabel": result.amplitude_coupling_label,
        "Integrated_AMFMPhaseLag_rad": result.amfm_phase_lag_rad,
        "Integrated_AMFMPhaseLag_degrees": result.amfm_phase_lag_degrees,
        "Integrated_AMFMPhaseLockingValue": result.amfm_phase_locking_value,
        "Integrated_AMFMPhaseStabilityLabel": result.amfm_phase_stability_label,
        "Integrated_NonlinearRegularityIndex": result.nonlinear_regular_index,
        "Integrated_SampleEntropy": result.sample_entropy,
        "Integrated_Determinism": result.determinism,
        "Integrated_LineLength": result.line_length,
        "Integrated_NonlinearCVRate_%": result.nonlinear_cv_rate_percent,
        "Integrated_NonlinearCVExtent_%": result.nonlinear_cv_extent_percent,
        "Integrated_NonlinearJitterLocal_%": result.nonlinear_jitter_local_percent,
        "Integrated_NonlinearShimmerLocal_%": result.nonlinear_shimmer_local_percent,
        "Integrated_RollingMeanInstabilityIndex": result.rolling_mean_instability_index,
        "Integrated_RollingPeakInstabilityIndex": result.rolling_peak_instability_index,
        "Integrated_RollingMeanConsistencyIndex": result.rolling_mean_consistency_index,
        "Integrated_RollingRateDrift_Hz_per_s": result.rolling_rate_drift_hz_per_s,
        "Integrated_RollingExtentDrift_cents_per_s": result.rolling_extent_drift_cents_per_s,
        "Integrated_RollingWindow_s": result.rolling_window_s,
        "Integrated_RollingStep_s": result.rolling_step_s,
        "Integrated_Feedback": " | ".join(result.feedback_lines),
        "Integrated_Notes": " | ".join(result.notes),
    }


def integrated_regularity_series_to_dataframe(result: IntegratedRegularityResult) -> pd.DataFrame:
    """Export sample-wise integrated regularity data."""
    t = np.asarray(result.times_uniform, dtype=float)
    n = len(t)
    if n == 0:
        return pd.DataFrame()

    data: Dict[str, Any] = {
        "Time_s": t,
        "Dynamic_Rate_Hz": _get_fixed_length(np.asarray(result.dynamic_rate_hz, dtype=float), n),
        "Dynamic_Extent_Cents": _get_fixed_length(np.asarray(result.dynamic_extent_cents, dtype=float), n),
        "Vibrato_Component_Cents": _get_fixed_length(np.asarray(result.vibrato_component_cents, dtype=float), n),
        "Stability_Score": _get_fixed_length(np.asarray(result.stability_score, dtype=float), n),
        "StableMask": _as_bool_array(result.stable_mask, n=n),
    }

    if result.vibrato_phase_rad is not None and len(result.vibrato_phase_rad) == n:
        data["Vibrato_Phase_Unwrapped_Rad"] = np.asarray(result.vibrato_phase_rad, dtype=float)
        data["Vibrato_Phase_Wrapped_Rad"] = _wrap_to_pi(np.asarray(result.vibrato_phase_rad, dtype=float))

    if result.amplitude_component_db is not None and len(result.amplitude_component_db) == n:
        data["Amplitude_Component_dB"] = np.asarray(result.amplitude_component_db, dtype=float)

    return pd.DataFrame(data)


def integrated_regularity_rolling_to_dataframe(result: IntegratedRegularityResult) -> pd.DataFrame:
    """Export rolling-window rate/extent regularity and excursion-balance data."""
    centers = np.asarray(result.rolling_centers_s, dtype=float)
    if centers.size == 0:
        return pd.DataFrame()

    df = pd.DataFrame({
        "Window_Center_s": centers,
        "Rate_Mean_Hz": np.asarray(result.rolling_rate_mean_hz, dtype=float),
        "Rate_CV_%": np.asarray(result.rolling_rate_cv_percent, dtype=float),
        "Extent_Mean_Cents": np.asarray(result.rolling_extent_mean_cents, dtype=float),
        "Extent_CV_%": np.asarray(result.rolling_extent_cv_percent, dtype=float),
        "Rate_DeltaAbs_Hz": np.asarray(result.rolling_rate_delta_abs_hz, dtype=float),
        "Extent_DeltaAbs_Cents": np.asarray(result.rolling_extent_delta_abs_cents, dtype=float),
        "Rolling_InstabilityIndex": np.asarray(result.rolling_instability_index, dtype=float),
        "Rolling_ConsistencyIndex": np.asarray(result.rolling_consistency_index, dtype=float),
    })

    exc_centers = np.asarray(result.excursion_centers_s, dtype=float)
    if exc_centers.size:
        exc_df = pd.DataFrame({
            "Excursion_Window_Center_s": exc_centers,
            "Upper_Excursion_Mean_Cents": np.asarray(result.upper_excursion_series_cents, dtype=float),
            "Lower_Excursion_Mean_Cents": np.asarray(result.lower_excursion_series_cents, dtype=float),
            "Excursion_Asymmetry_%": np.asarray(result.excursion_asymmetry_series_percent, dtype=float),
        })

        # Same window settings are normally used, so merge by index rather than
        # interpolating and risking artificial precision.
        m = min(len(df), len(exc_df))
        if m > 0:
            for col in exc_df.columns:
                df.loc[:m - 1, col] = exc_df[col].values[:m]

    return df


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def _add_gradient_background(ax, color_top="#0a1728", color_bottom="#0d1b2f"):
    cmap = LinearSegmentedColormap.from_list(
        "extended_org_dark_panel_grad",
        ["#0a1728", "#0d1b2f"],
    )
    grad = np.linspace(0, 1, 256).reshape(256, 1)
    ax.imshow(
        grad,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        interpolation="bicubic",
        alpha=1.0,
        zorder=0,
    )


def _style_legend(leg):
    if leg is None:
        return

    frame = leg.get_frame()
    frame.set_facecolor("#0d1d31")
    frame.set_edgecolor("#3a638d")
    frame.set_alpha(0.94)

    for txt in leg.get_texts():
        txt.set_color("#edf4ff")


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "N/A"


def _clean_label(value: str) -> str:
    return str(value or "not_available").replace("_", " ")


def _style_card_axis(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor("#0a1728")
    ax.set_title(
        title,
        fontsize=10.8,
        fontweight="bold",
        color="#edf4ff",
        pad=9,
    )
    ax.set_xlabel(xlabel, fontsize=8.8, color="#edf4ff")
    ax.set_ylabel(ylabel, fontsize=8.8, color="#edf4ff")
    ax.tick_params(axis="both", labelsize=8.0, colors="#edf4ff")
    ax.grid(alpha=0.34, color="#35506d", linewidth=0.8, linestyle="--")
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#365f8a")
        spine.set_linewidth(0.9)


def _draw_compact_gauge(ax, score, title="Extended organization"):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.00,
        0.98,
        title,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#edf4ff",
        transform=ax.transAxes,
    )

    gauge_ax = ax.inset_axes([0.00, 0.48, 1.00, 0.27])
    gauge_ax.axis("off")
    gauge_ax.set_xlim(0, 1)
    gauge_ax.set_ylim(0, 1)

    grad = np.linspace(0, 1, 256).reshape(1, 256)
    cmap = LinearSegmentedColormap.from_list(
        "extended_organization_gauge",
        ["#ef4444", "#f59e0b", "#10b981"],
    )

    gauge_ax.imshow(
        grad,
        extent=(0, 1, 0.28, 0.78),
        aspect="auto",
        cmap=cmap,
        alpha=0.92,
        interpolation="bicubic",
    )

    if np.isfinite(score):
        score = float(np.clip(score, 0.0, 100.0))
        xm = score / 100.0

        gauge_ax.axvline(
            xm,
            ymin=0.08,
            ymax=0.96,
            color="#edf4ff",
            linewidth=2.2,
        )

        gauge_ax.text(
            xm,
            1.02,
            f"{score:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#edf4ff",
            transform=gauge_ax.transAxes,
        )

    ax.text(
        0.00,
        0.37,
        "less organized",
        ha="left",
        va="top",
        fontsize=7.0,
        color="#b7c9e6",
        transform=ax.transAxes,
    )

    ax.text(
        1.00,
        0.37,
        "more organized",
        ha="right",
        va="top",
        fontsize=7.0,
        color="#b7c9e6",
        transform=ax.transAxes,
    )


def _wrap_feedback(lines, width=66, max_bullets=3, max_lines=7):
    import textwrap

    selected = []
    for line in lines:
        line = str(line).strip()
        if line:
            selected.append(line)
        if len(selected) >= max_bullets:
            break

    out = []
    for line in selected:
        wrapped = textwrap.fill(
            line,
            width=width,
            initial_indent="• ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        out.extend(wrapped.splitlines())

    if len(out) > max_lines:
        out = out[:max_lines - 1] + ["• ..."]

    return "\n".join(out)


def _draw_small_note(ax, text, x=0.03, y=0.96, fontsize=7.6):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=fontsize,
        color="#334155",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor="#cfd8dc",
            alpha=0.94,
        ),
        zorder=5,
    )


def plot_integrated_regularity_panel(
    result: IntegratedRegularityResult,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    """
    Create a redesigned report-ready multi-panel integrated regularity figure.

    This plot is the synthesis page. It should not repeat the full Dynamics
    or Nonlinear Regularity pages. It focuses on:
    - upper/lower excursion balance;
    - rolling rate/extent consistency;
    - phase-slip behavior;
    - integrated component scores;
    - AM/FM phase locking;
    - compact integrated interpretation.
    """
    base_name = os.path.basename(filename) if filename else "Extended Vibrato Organization"

    fig = plt.figure(figsize=(18.5, 11.4), facecolor="#07111f")
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.05],
        hspace=0.36,
        wspace=0.22,
    )

    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.065)

    fig.suptitle(
        f"VibratoScope - Extended Vibrato Organization\n{base_name}",
        fontsize=18,
        fontweight="bold",
        color="#edf4ff",
        y=0.965,
    )

    fig.text(
        0.035,
        0.970,
        "∿  VibratoScope",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#dbeafe",
    )

    palette = {
        "rate": "#f77f00",
        "extent": "#00b4d8",
        "stability": "#7c3aed",
        "rolling": "#2a9d8f",
        "phase": "#4361ee",
        "amplitude": "#ef476f",
        "warning": "#e76f51",
        "dark": "#1d3557",
        "muted": "#64748b",
        "grid": "#dbe3ec",
    }

    # ------------------------------------------------------------------
    # Panel A: upper/lower excursion balance
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    _add_gradient_background(ax1, "#ffffff", "#f5fbff")

    if result.excursion_centers_s.size:
        ax1.plot(
            result.excursion_centers_s,
            result.upper_excursion_series_cents,
            color=palette["extent"],
            linewidth=2.35,
            label="Upper excursion",
            zorder=3,
        )
        ax1.plot(
            result.excursion_centers_s,
            result.lower_excursion_series_cents,
            color=palette["rate"],
            linewidth=2.35,
            label="Lower excursion",
            zorder=4,
        )

        ax1.fill_between(
            result.excursion_centers_s,
            result.upper_excursion_series_cents,
            result.lower_excursion_series_cents,
            color="#93c5fd",
            alpha=0.08,
            zorder=2,
        )

        ax1b = ax1.twinx()
        ax1b.axhline(0, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.55)
        ax1b.plot(
            result.excursion_centers_s,
            result.excursion_asymmetry_series_percent,
            color=palette["warning"],
            linewidth=1.45,
            alpha=0.72,
            label="Asymmetry",
            zorder=5,
        )
        ax1b.set_ylabel("Asymmetry (%)", color=palette["warning"], fontsize=8.6)
        ax1b.tick_params(axis="y", colors=palette["warning"], labelsize=7.8)
        ax1b.spines["right"].set_color("#fca5a5")

        lines_a, labels_a = ax1.get_legend_handles_labels()
        lines_b, labels_b = ax1b.get_legend_handles_labels()
        leg1 = ax1.legend(
            lines_a + lines_b,
            labels_a + labels_b,
            loc="lower right",
            fontsize=7.5,
        )
        _style_legend(leg1)

        _draw_small_note(
            ax1,
            "Balance around the de-drifted vibrato midline.",
            x=0.03,
            y=0.08,
            fontsize=7.1,
        )
    else:
        ax1.text(
            0.5,
            0.5,
            "Upper/lower excursion series not available",
            transform=ax1.transAxes,
            ha="center",
            va="center",
            color="#64748b",
            fontsize=9.0,
        )

    _style_card_axis(
        ax1,
        "Upper/lower excursion balance",
        xlabel="Time (s)",
        ylabel="Mean excursion (cents)",
    )

    # ------------------------------------------------------------------
    # Panel B: rolling rate/extent consistency
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _add_gradient_background(ax2, "#ffffff", "#f6fff9")

    if result.rolling_centers_s.size:
        ax2.plot(
            result.rolling_centers_s,
            result.rolling_consistency_index,
            color=palette["rolling"],
            linewidth=2.55,
            label="Rolling consistency",
            zorder=4,
        )
        ax2.fill_between(
            result.rolling_centers_s,
            0,
            result.rolling_consistency_index,
            color=palette["rolling"],
            alpha=0.14,
            zorder=2,
        )
        ax2.plot(
            result.rolling_centers_s,
            result.rolling_instability_index,
            color=palette["warning"],
            linewidth=1.85,
            alpha=0.82,
            label="Rolling instability",
            zorder=5,
        )

        _draw_small_note(
            ax2,
            f"Window: {_fmt(result.rolling_window_s, 2)} s | Step: {_fmt(result.rolling_step_s, 2)} s",
            x=0.03,
            y=0.96,
            fontsize=7.3,
        )
    else:
        ax2.text(
            0.5,
            0.5,
            "Rolling analysis not available",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            color="#64748b",
            fontsize=9.0,
        )

    ax2.set_ylim(0, 105)
    _style_card_axis(
        ax2,
        "Rolling rate/extent consistency",
        xlabel="Time (s)",
        ylabel="Index (0-100)",
    )
    leg2 = ax2.legend(loc="lower left", fontsize=7.5)
    _style_legend(leg2)

    # ------------------------------------------------------------------
    # Panel C: stability and phase-slip behavior
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    _add_gradient_background(ax3, "#ffffff", "#f8f7ff")

    if result.times_uniform.size:
        ax3.plot(
            result.times_uniform,
            result.stability_score,
            color=palette["stability"],
            linewidth=2.45,
            label="Stability score",
            zorder=4,
        )
        ax3.fill_between(
            result.times_uniform,
            0,
            result.stability_score,
            color=palette["stability"],
            alpha=0.12,
            zorder=2,
        )

        if result.stable_mask.size == result.times_uniform.size and np.any(result.stable_mask):
            stable_band = np.where(result.stable_mask, 1.0, np.nan)
            ax3.fill_between(
                result.times_uniform,
                0,
                stable_band,
                color=palette["rolling"],
                alpha=0.13,
                label="Detected stable samples",
                zorder=1,
            )

    ax3.axhline(0.55, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.60)

    phase_text = (
        f"Phase-slip continuity: {_fmt(result.phase_continuity_index, 1)}\n"
        f"Phase slips: {result.phase_slip_count}\n"
        f"Slip fraction: {_fmt(result.phase_slip_fraction, 3)}\n"
        f"Initial polarity: {_clean_label(result.initial_polarity)}"
    )
    _draw_small_note(ax3, phase_text, x=0.03, y=0.96, fontsize=7.6)

    ax3.set_ylim(-0.02, 1.08)
    _style_card_axis(
        ax3,
        "Stability and phase-slip behavior",
        xlabel="Time (s)",
        ylabel="Normalized score",
    )
    leg3 = ax3.legend(loc="lower left", fontsize=7.5)
    _style_legend(leg3)

    # ------------------------------------------------------------------
    # Panel D: integrated score components
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 0])
    _add_gradient_background(ax4, "#ffffff", "#fffaf4")

    comp_labels = [
        "Dynamic\nstability",
        "Nonlinear\nregularity",
        "Phase-slip\ncontinuity",
        "Excursion\nbalance",
        "AM/FM\nphase lock",
        "Rolling\nconsistency",
    ]
    comp_values = np.array(
        [
            result.dynamic_stability_component,
            result.nonlinear_regularity_component,
            result.phase_continuity_component,
            result.excursion_balance_component,
            result.amfm_phase_locking_component,
            result.rolling_consistency_component,
        ],
        dtype=float,
    )

    comp_colors = [
        palette["stability"],
        palette["rolling"],
        palette["phase"],
        palette["extent"],
        palette["amplitude"],
        palette["rate"],
    ]

    x = np.arange(len(comp_labels))
    bars = ax4.bar(
        x,
        np.nan_to_num(comp_values, nan=0.0),
        color=comp_colors,
        alpha=0.86,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    for bar, val, color in zip(bars, comp_values, comp_colors):
        label = _fmt(val, 1)
        y = 2.0 if not np.isfinite(val) else min(float(val) + 2.2, 102.0)
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            y,
            label,
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
            color=color,
            zorder=5,
        )

    ax4.set_xticks(x)
    ax4.set_xticklabels(comp_labels, fontsize=7.5)
    ax4.set_ylim(0, 108)
    ax4.axhline(70, color="#94a3b8", linestyle="--", linewidth=0.85, alpha=0.45)
    _style_card_axis(
        ax4,
        "Integrated score components",
        xlabel="",
        ylabel="Component score (0-100)",
    )

    # ------------------------------------------------------------------
    # Panel E: AM/FM phase locking
    # ------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[1, 1])
    _add_gradient_background(ax5, "#ffffff", "#fff8fb")

    has_am = (
        result.amplitude_component_db is not None
        and len(result.amplitude_component_db) == len(result.times_uniform)
        and result.times_uniform.size > 0
    )

    if has_am:
        if result.vibrato_component_cents.size == len(result.times_uniform):
            fm = result.vibrato_component_cents.copy()
        else:
            fm = result.dynamic_extent_cents.copy()

        am = result.amplitude_component_db.copy()

        valid_fm = np.isfinite(fm)
        valid_am = np.isfinite(am)

        if np.sum(valid_fm) >= 3:
            fm[valid_fm] = (
                (fm[valid_fm] - np.nanmean(fm[valid_fm]))
                / (np.nanstd(fm[valid_fm]) + 1e-12)
            )

        if np.sum(valid_am) >= 3:
            am[valid_am] = (
                (am[valid_am] - np.nanmean(am[valid_am]))
                / (np.nanstd(am[valid_am]) + 1e-12)
            )

        ax5.plot(
            result.times_uniform,
            fm,
            color=palette["phase"],
            linewidth=1.95,
            label="FM component (z)",
            zorder=3,
        )
        ax5.plot(
            result.times_uniform,
            am,
            color=palette["amplitude"],
            linewidth=1.95,
            label="AM component (z)",
            zorder=4,
        )

        plv_text = (
            f"PLV = {_fmt(result.amfm_phase_locking_value, 2)}\n"
            f"{_clean_label(result.amfm_phase_stability_label)}"
        )
        _draw_small_note(ax5, plv_text, x=0.03, y=0.96, fontsize=7.6)

        _style_card_axis(
            ax5,
            "AM/FM phase locking",
            xlabel="Time (s)",
            ylabel="Normalized component",
        )
        leg5 = ax5.legend(loc="lower left", fontsize=7.5)
        _style_legend(leg5)

    else:
        labels = ["Upper", "Lower"]
        values = [result.upper_excursion_mean_cents, result.lower_excursion_mean_cents]
        colors = [palette["extent"], palette["rate"]]

        bars = ax5.bar(
            labels,
            np.nan_to_num(values, nan=0.0),
            color=colors,
            alpha=0.86,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

        for bar, val, color in zip(bars, values, colors):
            y = 2.0 if not np.isfinite(val) else float(val) + 1.0
            ax5.text(
                bar.get_x() + bar.get_width() / 2.0,
                y,
                _fmt(val, 1),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=color,
            )

        _draw_small_note(
            ax5,
            f"Excursion balance: {_clean_label(result.excursion_balance_label)}",
            x=0.03,
            y=0.96,
            fontsize=7.6,
        )

        _style_card_axis(
            ax5,
            "Excursion balance summary",
            xlabel="Excursion side",
            ylabel="Mean excursion (cents)",
        )

    # ------------------------------------------------------------------
    # Panel F: compact integrated summary
    # ------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[1, 2])
    _add_gradient_background(ax6, "#ffffff", "#f7fbff")
    ax6.axis("off")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)

    gauge_ax = ax6.inset_axes([0.06, 0.790, 0.88, 0.165])
    _draw_compact_gauge(
        gauge_ax,
        result.extended_vibrato_organization_index
        if np.isfinite(result.extended_vibrato_organization_index)
        else result.integrated_regularity_index,
        title="Extended organization",
    )

    summary_rows = [
        ["Label", _clean_label(result.integrated_label)],
        ["Reliability", _clean_label(result.reliability_label)],
        ["Excerpt", _clean_label(result.excerpt_kind)],
        ["Initial polarity", _clean_label(result.initial_polarity)],
        ["Phase-slip cont.", _fmt(result.phase_continuity_index, 1)],
        ["Phase slips", str(result.phase_slip_count)],
        ["Excursion asym.", f"{_fmt(result.excursion_asymmetry_percent, 1)}%"],
        ["AM/FM PLV", _fmt(result.amfm_phase_locking_value, 2)],
        ["Rolling instability", _fmt(result.rolling_mean_instability_index, 1)],
    ]

    if result.integrated_score_adjustment_note:
        summary_rows.append(["Uncapped score", _fmt(result.integrated_uncapped_index, 1)])

    table_ax = ax6.inset_axes([0.05, 0.345, 0.90, 0.390])
    table_ax.axis("off")

    tbl = table_ax.table(
        cellText=summary_rows,
        colLabels=["Metric", "Value"],
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.0)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#365f8a")
        cell.set_linewidth(0.65)

        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(fontweight="bold", color="#edf4ff")
        else:
            cell.set_facecolor("#0b1a2e" if row % 2 == 1 else "#10243a")
            if col == 1:
                cell.set_text_props(color="#dbeafe", fontweight="bold")
            else:
                cell.set_text_props(color="#b7c9e6")

    feedback_lines = list(result.feedback_lines)

    if result.integrated_score_adjustment_note:
        feedback_lines.append(
            "Score interpreted conservatively because this ROI is dynamically fragmented or transition-rich."
        )

    if feedback_lines:
        feedback_text = _wrap_feedback(
            feedback_lines,
            width=68,
            max_bullets=3,
            max_lines=7,
        )
    else:
        feedback_text = "• Integrated interpretation unavailable for this selection."

    feedback_ax = ax6.inset_axes([0.05, 0.085, 0.90, 0.205])
    feedback_ax.axis("off")
    feedback_ax.text(
        0.00,
        1.00,
        "Feedback",
        transform=feedback_ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#edf4ff",
    )
    feedback_ax.text(
        0.00,
        0.78,
        feedback_text,
        transform=feedback_ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#edf4ff",
        linespacing=1.13,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#0b1a2e",
            edgecolor="#365f8a",
            alpha=0.98,
        ),
    )

    ax6.text(
        0.05,
        0.030,
        "Extended organization combines dynamic, nonlinear, phase, excursion, AM/FM, and rolling-consistency components.",
        transform=ax6.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="#b7c9e6",
    )

    if save_path is None:
        save_path = "integrated_vibrato_regularity.png"

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path


# -----------------------------------------------------------------------------
# Backward-friendly aliases
# -----------------------------------------------------------------------------

analyze_integrated_regularity = analyze_integrated_vibrato_regularity
integrated_result_to_dict = integrated_regularity_result_to_dict
integrated_series_to_dataframe = integrated_regularity_series_to_dataframe
integrated_rolling_to_dataframe = integrated_regularity_rolling_to_dataframe
