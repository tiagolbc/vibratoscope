from __future__ import annotations

"""
vibrato_advanced_options.py
===========================

Centralized defaults and GUI help text for optional advanced VibratoScope
analysis layers.

This file is intentionally independent from the GUI. The GUI can import these
constants later and merge them into its existing analysis_options and
ANALYSIS_OPTION_HELP dictionaries.

The goal is to keep every new feature optional and avoid changing the existing
analysis pipeline.
"""

from typing import Dict, Any


ADVANCED_ANALYSIS_DEFAULTS: Dict[str, Any] = {
    # Optional modulation-shape layer
    "enable_modulation_shape": False,
    "modulation_shape_min_freq_hz": 2.0,
    "modulation_shape_max_freq_hz": 15.0,
    "modulation_shape_compute_rolling": True,
    "modulation_shape_rolling_window_s": 0.80,
    "modulation_shape_rolling_step_s": 0.10,

    # Optional experimental source-filter AM/FM layer
    "enable_source_filter_amfm": False,
    "source_filter_amfm_max_harmonic": 12,
    "source_filter_amfm_max_frequency_hz": 5000.0,
    "source_filter_amfm_window_ms": 46.0,
    # 2.2.0: the window actually used is min(window_ms, window_periods / median F0).
    "source_filter_amfm_window_periods": 6.0,
    "source_filter_amfm_step_ms": 5.0,
    "source_filter_amfm_bandpass_low_hz": 2.0,
    "source_filter_amfm_bandpass_high_hz": 15.0,
    "source_filter_amfm_bandpass_order": 4,
    "source_filter_amfm_min_valid_harmonics": 3,
    "source_filter_amfm_export_harmonic_table": True,
}


ADVANCED_ANALYSIS_OPTION_HELP: Dict[str, str] = {
    "enable_modulation_shape": (
        "Modulation shape analysis\n\n"
        "What it is:\n"
        "This optional layer analyzes the shape of the frequency-modulation function of the vibrato.\n\n"
        "What it adds:\n"
        "It estimates modulation-spectrum descriptors, dominant modulation frequency, a DAFmod-inspired purity ratio, spectral entropy, waveform similarity across cycles, and shape asymmetry.\n\n"
        "Important:\n"
        "This is not the same as the whole vibrato regularity construct. A vibrato can be regular and organized without being a pure sine wave. This option describes sinusoidal purity and modulation shape, not overall quality.\n\n"
        "If enabled:\n"
        "Additional CSV files and a Modulation Shape figure are generated.\n\n"
        "If disabled:\n"
        "The existing Final Analysis, Dynamics, Nonlinear Regularity, Integrated Regularity, and Research Profile outputs remain unchanged."
    ),
    "modulation_shape_min_freq_hz": (
        "Modulation shape minimum frequency (Hz)\n\n"
        "What it is:\n"
        "The lower frequency boundary used when computing the modulation spectrum of the vibrato component.\n\n"
        "If you increase it:\n"
        "Very slow pitch drift and slow modulation components are excluded more aggressively.\n\n"
        "If you decrease it:\n"
        "Slower oscillatory behavior is retained, but some pitch drift may enter the shape analysis.\n\n"
        "Typical use:\n"
        "2.0 Hz is a good default for broad vibrato research because it keeps slower vibrato-like behavior while still rejecting most drift."
    ),
    "modulation_shape_max_freq_hz": (
        "Modulation shape maximum frequency (Hz)\n\n"
        "What it is:\n"
        "The upper frequency boundary used when computing the modulation spectrum of the vibrato component.\n\n"
        "If you increase it:\n"
        "Faster modulation components and possible tracking noise are retained.\n\n"
        "If you decrease it:\n"
        "The shape analysis becomes more restrictive and may suppress fast irregular components.\n\n"
        "Typical use:\n"
        "15.0 Hz is a broad research-oriented default. For stricter classical singing vibrato work, a lower ceiling may be considered."
    ),
    "modulation_shape_compute_rolling": (
        "Rolling modulation shape\n\n"
        "What it is:\n"
        "This computes modulation-shape descriptors in short moving windows across the note.\n\n"
        "What it adds:\n"
        "It shows whether the dominant modulation component, spectral entropy, and purity ratio change over time.\n\n"
        "If enabled:\n"
        "The software exports a rolling modulation-shape CSV and displays a rolling panel in the modulation-shape figure.\n\n"
        "If disabled:\n"
        "Only the global modulation-shape descriptors are computed."
    ),
    "modulation_shape_rolling_window_s": (
        "Modulation shape rolling window (seconds)\n\n"
        "What it is:\n"
        "The time duration of each local window used for rolling modulation-shape analysis.\n\n"
        "If you increase it:\n"
        "The rolling estimates become more stable, but short local changes may be smoothed out.\n\n"
        "If you decrease it:\n"
        "The rolling estimates become more local, but they may become less reliable if too few vibrato cycles are present.\n\n"
        "Typical use:\n"
        "0.80 s is a reasonable compromise for sustained sung notes."
    ),
    "modulation_shape_rolling_step_s": (
        "Modulation shape rolling step (seconds)\n\n"
        "What it is:\n"
        "The time step between consecutive rolling modulation-shape windows.\n\n"
        "If you decrease it:\n"
        "You get a denser local track, but more overlapping windows and larger output files.\n\n"
        "If you increase it:\n"
        "You get fewer local estimates and smaller outputs, but a coarser time-varying description.\n\n"
        "Typical use:\n"
        "0.10 s gives a detailed rolling track without being too heavy."
    ),

    "enable_source_filter_amfm": (
        "Experimental source-filter AM/FM coupling\n\n"
        "What it is:\n"
        "This optional experimental layer separates the amplitude modulation of each harmonic into the part that a fixed spectral envelope predicts (an instantaneous function of F0) and the rest.\n\n"
        "Why it matters:\n"
        "Amplitude modulation in vibrato may occur because frequency-modulated harmonics move through vocal-tract resonances. Therefore, observed AM is not automatically proof of active amplitude vibrato.\n\n"
        "What it adds:\n"
        "It estimates observed harmonic-level AM, the AM predicted by a fixed spectral envelope, the remainder, and coupling between FM and AM at 1x and 2x the vibrato rate, with p-values that use the number of vibrato cycles.\n\n"
        "Important:\n"
        "This is experimental and should not be treated as a validated clinical or pedagogical score. It is most appropriate for controlled recordings and sustained vowels."
    ),
    "source_filter_amfm_max_harmonic": (
        "Source-filter AM/FM maximum harmonic\n\n"
        "Highest harmonic number used when estimating harmonic-level amplitude modulation. Higher values include more spectral detail but can become unreliable in noisy or high-pitched recordings."
    ),
    "source_filter_amfm_max_frequency_hz": (
        "Source-filter AM/FM maximum frequency (Hz)\n\n"
        "Upper frequency limit for harmonic-amplitude tracking. Harmonics above this value are ignored."
    ),
    "source_filter_amfm_window_ms": (
        "Source-filter AM/FM analysis window (ms)\n\n"
        "Upper limit of the window used to measure harmonic levels. The window actually used is the shorter of this value and six periods of the median F0. Each harmonic is followed in frequency before windowing, so vibrato itself does not lower the measured level. Longer windows blur amplitude changes at twice the vibrato rate."
    ),
    "source_filter_amfm_step_ms": (
        "Source-filter AM/FM time step (ms)\n\n"
        "Hop size between spectral frames. Smaller values produce a denser AM/FM track but require more computation."
    ),
    "source_filter_amfm_bandpass_low_hz": (
        "Source-filter AM/FM band-pass low cut (Hz)\n\n"
        "Lower cutoff used to isolate amplitude modulation in the vibrato range. Slower loudness changes (crescendo, decrescendo) are removed from every summary value."
    ),
    "source_filter_amfm_bandpass_high_hz": (
        "Source-filter AM/FM band-pass high cut (Hz)\n\n"
        "Upper cutoff used to isolate amplitude modulation in the vibrato range."
    ),
    "source_filter_amfm_min_valid_harmonics": (
        "Minimum valid harmonics for source-filter AM/FM\n\n"
        "Minimum number of tracked harmonics required for the experimental source-filter AM/FM estimate to be considered usable."
    ),
}


ADVANCED_CREDITS_ADDITION = (
    "\n\nAdditional optional advanced layers implemented independently in Vibrato Scope include:\n"
    "• Modulation Shape analysis: a DAFmod-inspired, transparent description of sinusoidal purity, modulation-spectrum concentration, waveform similarity, and non-sinusoidal vibrato shape.\n"
    "• Experimental Source-filter AM/FM analysis: an optional layer that describes how much of the observed amplitude modulation is predicted by harmonics moving through a fixed spectral envelope.\n\n"
    "Important note: these layers are optional research descriptors. They do not replace the standard cycle-based, dynamic, nonlinear, or integrated outputs."
)
