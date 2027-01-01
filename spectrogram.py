# spectrogram.py

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import librosa
import librosa.display
import parselmouth
from parselmouth import SpectralAnalysisWindowShape

from utils import frequency_to_note_name

########################################
# INTERNAL HELPERS
########################################

def _as_float_array(x):
    return np.asarray(x, dtype=float).ravel()


def _safe_remove_pitch_axis(ax):
    """
    Remove previously created twin pitch axis if it exists.
    """
    if hasattr(ax, "_pitch_axis"):
        try:
            ax._pitch_axis.remove()
        except Exception:
            pass
        try:
            del ax._pitch_axis
        except Exception:
            pass


def _safe_valid_time_pitch(times, pitch_hz):
    """
    Return finite, positive pitch points aligned with valid times.
    """
    times = _as_float_array(times)
    pitch_hz = _as_float_array(pitch_hz)

    n = min(len(times), len(pitch_hz))
    times = times[:n]
    pitch_hz = pitch_hz[:n]

    valid = np.isfinite(times) & np.isfinite(pitch_hz) & (pitch_hz > 0)
    return times[valid], pitch_hz[valid]


def _safe_save_figure(fig, save_path=None, dpi=300):
    """
    Save figure only if a path is provided.
    """
    if save_path:
        fig.savefig(save_path, dpi=dpi)
    return save_path


def _format_entropy_value(value):
    if np.isinf(value):
        return "∞"
    if np.isfinite(value):
        return f"{value:.2f}"
    return "NaN"


# Upper limit of the first view when F0 is drawn on the spectrogram axis
VIEW_HARMONICS = 6.0
VIEW_MIN_TOP_HZ = 1000.0


def _spectrogram_view_top(pitch_hz, max_freq):
    """Upper limit (Hz) of the first view: six times the median F0.

    On a 0-5000 Hz axis a vibrato of 50 cents at C4 is less than 2 pixels
    high. Six harmonics keep the vibrato visible, in the same proportion for
    low and high notes, next to the harmonics used to check the contour. The
    limit is at least 1000 Hz, never cuts the contour, and never exceeds
    ``max_freq``. The rest of the spectrogram is reached by zooming out.
    """
    pitch_hz = _as_float_array(pitch_hz)
    pitch_hz = pitch_hz[np.isfinite(pitch_hz) & (pitch_hz > 0)]
    if pitch_hz.size == 0:
        return float(max_freq)
    top = max(VIEW_MIN_TOP_HZ, VIEW_HARMONICS * float(np.median(pitch_hz)), 1.15 * float(np.max(pitch_hz)))
    return float(min(float(max_freq), top))


########################################
# PLOTTING FUNCTIONS
########################################

def plot_spectrogram(
    ax,
    audio_data,
    sr,
    times,
    pitch_hz,
    spectrogram_type,
    file_path,
    pitch_method,
    vmin=-80,
    vmax=0,
    max_freq=5000,
    pitch_ylim=(50, 1000),
    shared_f0_axis=True,
):
    """
    Plot the selected spectrogram type with optional F0 overlay.

    With ``shared_f0_axis=True`` (2.2.1, C27) the F0 contour is drawn on the
    frequency axis of the spectrogram, so a correct contour lies on the first
    harmonic and one on another harmonic is seen as such. ``False`` restores
    the separate F0 axis on the right, scaled to ``pitch_ylim``, of earlier
    versions. Values outside ``pitch_ylim`` are not drawn in either case.
    """
    ax.clear()
    _safe_remove_pitch_axis(ax)

    audio_data = _as_float_array(audio_data)
    times_valid, pitch_valid = _safe_valid_time_pitch(times, pitch_hz)

    if spectrogram_type == "standard":
        n_fft = 2048
        hop_length = 256
        D = librosa.amplitude_to_db(
            np.abs(librosa.stft(audio_data, n_fft=n_fft, hop_length=hop_length)),
            ref=np.max
        )
        # Keep the full STFT matrix when using ``specshow``.  Truncating the
        # rows first causes librosa to infer a different FFT size and therefore
        # an incorrect frequency axis.  The visible range is limited with ylim.
        librosa.display.specshow(
            D,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="hz",
            ax=ax,
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylim(0, max_freq)
        ax.set_yticks([0, 1000, 2000, 3000, 4000, 5000])

    elif spectrogram_type == "mel":
        n_mels = 256
        S = librosa.feature.melspectrogram(
            y=audio_data,
            sr=sr,
            n_fft=2048,
            hop_length=256,
            n_mels=n_mels,
            fmax=max_freq
        )
        S_db = librosa.power_to_db(S, ref=np.max)

        librosa.display.specshow(
            S_db,
            sr=sr,
            hop_length=256,
            x_axis="time",
            y_axis="mel",
            fmax=max_freq,
            ax=ax,
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylim(0, max_freq)
        ax.set_yticks([0, 1000, 2000, 3000, 4000, 5000])

    elif spectrogram_type == "praat_narrow":
        snd = parselmouth.Sound(file_path)
        spec = snd.to_spectrogram(
            window_length=0.03,
            maximum_frequency=max_freq,
            window_shape=SpectralAnalysisWindowShape.GAUSSIAN
        )
        S = spec.values
        db = 10 * np.log10(S + np.finfo(float).eps)
        max_db = np.nanmax(db)
        db = np.clip(db, max_db - 70, max_db)

        extent = [spec.xmin, spec.xmax, spec.ymin, spec.ymax]
        ax.imshow(
            db,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="Greys_r"
        )
        ax.set_xlim(spec.xmin, spec.xmax)
        ax.set_ylim(0, max_freq)
        ax.set_yticks([0, 1000, 2000, 3000, 4000, 5000])

    else:  # "cqt"
        hop_length = 256
        bins_per_octave = 24
        fmin_cqt = max(20.0, float(librosa.note_to_hz("C1")))
        max_cqt = min(float(max_freq), 0.95 * float(sr) / 2.0)
        n_bins = max(12, int(np.floor(bins_per_octave * np.log2(max_cqt / fmin_cqt))))
        C = librosa.cqt(
            audio_data,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin_cqt,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
        )
        C_db = librosa.amplitude_to_db(np.abs(C), ref=np.max)
        librosa.display.specshow(
            C_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="cqt_hz",
            fmin=fmin_cqt,
            bins_per_octave=bins_per_octave,
            ax=ax,
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylim(fmin_cqt, max_cqt)

    # Overlay pitch contour on the frequency axis of the spectrogram
    if shared_f0_axis:
        shown = (pitch_valid >= pitch_ylim[0]) & (pitch_valid <= pitch_ylim[1])
        if np.any(shown):
            time_limits = ax.get_xlim()
            frequency_limits = ax.get_ylim()
            ax.plot(
                times_valid[shown],
                pitch_valid[shown],
                color="#00e5ff",
                linewidth=2.0,
                alpha=0.98,
                zorder=50,
                solid_capstyle="round",
                label=f"F0 ({pitch_method.upper()})",
            )
            ax.set_xlim(time_limits)
            if spectrogram_type == "cqt":
                ax.set_ylim(frequency_limits)
            else:
                ax.set_ylim(0, _spectrogram_view_top(pitch_valid[shown], max_freq))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.legend(loc="upper right", fontsize=9)

    # Earlier versions: pitch contour on a secondary axis
    elif len(times_valid) > 0 and len(pitch_valid) > 0:
        ax2 = ax.twinx()
        ax2.set_ylim(*pitch_ylim)
        ax2.set_ylabel("F0 (Hz)", color="#37bdb4")
        ax2.tick_params(axis="y", colors="#37bdb4")
        ax2.spines["right"].set_color("#37bdb4")

        pitch_mask = (
            np.isfinite(pitch_valid)
            & (pitch_valid >= pitch_ylim[0])
            & (pitch_valid <= pitch_ylim[1])
        )
        if np.any(pitch_mask):
            ax2.plot(
                times_valid[pitch_mask],
                pitch_valid[pitch_mask],
                color="#00e5ff",
                linewidth=2.8,
                alpha=0.98,
                zorder=50,
                solid_capstyle="round",
            )

        ax.plot(
            [],
            [],
            color="#00e5ff",
            linewidth=2.8,
            label=f"F0 ({pitch_method.upper()})",
        )
        ax.legend(loc="upper right", fontsize=9)
        ax._pitch_axis = ax2

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"{spectrogram_type.replace('_', ' ').title()} Spectrogram & F0 ({pitch_method.upper()})")


def plot_before_after_filter(t_uniform, cents_uniform, filtered_cents, save_path="analysis_before_after_filter.png"):
    """
    Create a two-panel figure showing:
    1) the centered pitch contour in cents
    2) the filtered vibrato component in cents

    This version keeps the same file output logic, but uses clearly different
    colors for the two signals so the distinction is visually obvious.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    t_uniform = np.asarray(t_uniform, dtype=float)
    cents_uniform = np.asarray(cents_uniform, dtype=float)
    filtered_cents = np.asarray(filtered_cents, dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Before and After Filtering", fontsize=14, fontweight="bold")

    # ------------------------------------------------------------
    # Top panel: centered pitch contour
    # ------------------------------------------------------------
    ax1 = axes[0]
    valid_raw = np.isfinite(t_uniform) & np.isfinite(cents_uniform)
    if np.any(valid_raw):
        ax1.plot(
            t_uniform[valid_raw],
            cents_uniform[valid_raw],
            color="#4c78a8",   # blue
            linewidth=1.4,
            label="Centered Pitch"
        )
    ax1.axhline(0, color="0.6", linewidth=0.8, linestyle="--")
    ax1.set_title("Centered Pitch Contour", fontsize=11)
    ax1.set_ylabel("Cents", fontsize=10)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=9)

    # ------------------------------------------------------------
    # Bottom panel: filtered vibrato component
    # ------------------------------------------------------------
    ax2 = axes[1]
    valid_filt = np.isfinite(t_uniform) & np.isfinite(filtered_cents)
    if np.any(valid_filt):
        ax2.plot(
            t_uniform[valid_filt],
            filtered_cents[valid_filt],
            color="#e15759",   # red/orange
            linewidth=1.6,
            label="Vibrato Component (Filtered)"
        )
    ax2.axhline(0, color="0.6", linewidth=0.8, linestyle="--")
    ax2.set_title("Filtered Vibrato Component", fontsize=11)
    ax2.set_xlabel("Time (s)", fontsize=10)
    ax2.set_ylabel("Cents", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_peaks_troughs(
    t_valid,
    cents_filtered,
    peaks,
    troughs,
    save_path="peak_trough_detection.png",
    title="Peak and Trough Detection",
):
    """
    Plot filtered contour with detected peaks and troughs.
    """
    t_valid = _as_float_array(t_valid)
    cents_filtered = _as_float_array(cents_filtered)
    peaks = np.asarray(peaks, dtype=int)
    troughs = np.asarray(troughs, dtype=int)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_valid, cents_filtered, label="Filtered Signal")

    if len(peaks) > 0:
        good_peaks = peaks[(peaks >= 0) & (peaks < len(t_valid))]
        ax.plot(t_valid[good_peaks], cents_filtered[good_peaks], "ro", label="Peaks")

    if len(troughs) > 0:
        good_troughs = troughs[(troughs >= 0) & (troughs < len(t_valid))]
        ax.plot(t_valid[good_troughs], cents_filtered[good_troughs], "go", label="Troughs")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cents (centered)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    _safe_save_figure(fig, save_path)
    plt.close(fig)
    return save_path


def plot_vibrato_rate(df, df_smoothed, save_path="vibrato_rate.png"):
    """
    Plot raw and smoothed vibrato rate per half-cycle.
    """
    df_plot = df.copy()
    if "VibratoRate" not in df_plot.columns:
        df_plot["VibratoRate"] = 1.0 / (2.0 * df_plot["cycle_time"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df_plot.index, df_plot["VibratoRate"], "k.-", label="Rate")

    if df_smoothed is not None and not df_smoothed.empty and ("cycle_time", "mean") in df_smoothed.columns:
        smoothed_rate = 1.0 / (2.0 * df_smoothed[("cycle_time", "mean")])
        ax.plot(smoothed_rate.index, smoothed_rate, "b.-", label="Smoothed Rate")

    ax.set_title("Vibrato Rate per Half-Cycle")
    ax.set_xlabel("Cycle #")
    ax.set_ylabel("Rate (Hz)")
    ax.legend(fontsize=8)
    plt.tight_layout()

    _safe_save_figure(fig, save_path)
    plt.close(fig)
    return save_path


def final_plot(
    df,
    df_smoothed,
    summary_data,
    jitter_metrics,
    cv_rate,
    cv_extent,
    cv_rate_smooth,
    cv_extent_smooth,
    filename,
    sampen_rate,
    sampen_extent,
    sampen_cycle_time,
    sampen_target,
    sampen_distance,
    title="Vibrato Scope: Final Analysis",
    show_figure=True,
    save_path=None,
):
    """
    Creates a final summary plot for Vibrato Scope 2.0.

    This function is kept for compatibility, but updated to:
    - show RFC
    - show correct CV values
    - include extent mode and filter comparison information
    - avoid saving generic filenames automatically unless save_path is provided
    """
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9])
    fig.subplots_adjust(hspace=0.55, wspace=0.32, left=0.05, right=0.97, top=0.90, bottom=0.05)

    fig.suptitle(
        f"{title}\n"
        f"File: {os.path.basename(filename)}\n"
        f"Pitch Method: {summary_data.get('PitchMethod', 'N/A').upper()} | "
        f"Extent Mode: {summary_data.get('ExtentMode', 'HOE')}",
        fontsize=14,
        fontweight="bold"
    )

    df_plot = df.copy()
    if "VibratoRate" not in df_plot.columns:
        df_plot["VibratoRate"] = 1.0 / (2.0 * df_plot["cycle_time"])
    if "rfc_cents_per_s" not in df_plot.columns:
        df_plot["rfc_cents_per_s"] = df_plot["VibratoRate"] * df_plot["half_extent_cents"]

    # Row 0
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df_plot.index, df_plot["VibratoRate"], "k.-")
    ax1.set_title("Raw Rate (Hz)", fontsize=10)
    ax1.set_xlabel("Cycle #", fontsize=9)
    ax1.set_ylabel("Rate (Hz)", fontsize=9)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df_plot.index, df_plot["half_extent_cents"], "m.-")
    ax2.set_title(f"Raw Half-Extent ({summary_data.get('ExtentMode', 'HOE')})", fontsize=10)
    ax2.set_xlabel("Cycle #", fontsize=9)
    ax2.set_ylabel("Extent (cents)", fontsize=9)

    ax3 = fig.add_subplot(gs[0, 2])
    if df_smoothed is not None and not df_smoothed.empty and ("cycle_time", "mean") in df_smoothed.columns:
        rate_smooth = 1.0 / (2.0 * df_smoothed[("cycle_time", "mean")])
        ax3.plot(rate_smooth.index, rate_smooth, "b.-")
    ax3.set_title("Smoothed Rate (Hz)", fontsize=10)
    ax3.set_xlabel("Cycle #", fontsize=9)
    ax3.set_ylabel("Rate (Hz)", fontsize=9)

    # Row 1
    ax4 = fig.add_subplot(gs[1, 0])
    if df_smoothed is not None and not df_smoothed.empty and ("half_extent_cents", "mean") in df_smoothed.columns:
        extent_smooth = df_smoothed[("half_extent_cents", "mean")]
        ax4.plot(extent_smooth.index, extent_smooth, "c.-")
    ax4.set_title(f"Smoothed Half-Extent ({summary_data.get('ExtentMode', 'HOE')})", fontsize=10)
    ax4.set_xlabel("Cycle #", fontsize=9)
    ax4.set_ylabel("Extent (cents)", fontsize=9)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(df_plot.index, df_plot["rfc_cents_per_s"], "g.-")
    ax5.set_title("Rate of Frequency Change (RFC)", fontsize=10)
    ax5.set_xlabel("Cycle #", fontsize=9)
    ax5.set_ylabel("cents/s", fontsize=9)

    ax6 = fig.add_subplot(gs[1, 2])
    labels = ["Rate", "Extent", "CycleTime"]
    values = [
        0.0 if not np.isfinite(sampen_rate) else float(sampen_rate),
        0.0 if not np.isfinite(sampen_extent) else float(sampen_extent),
        0.0 if not np.isfinite(sampen_cycle_time) else float(sampen_cycle_time),
    ]
    ax6.bar(labels, values)
    max_val = max(values) if values else 1.0
    offset = max(max_val * 0.1, 0.1)
    ax6.text(0, values[0] + offset, _format_entropy_value(sampen_rate), ha="center", fontsize=9)
    ax6.text(1, values[1] + offset, _format_entropy_value(sampen_extent), ha="center", fontsize=9)
    ax6.text(2, values[2] + offset, _format_entropy_value(sampen_cycle_time), ha="center", fontsize=9)
    ax6.set_ylim(0, max_val + 2 * offset)
    ax6.set_title("Sample Entropy (Filtered, Raw)", fontsize=10)

    # Row 2 summary table
    ax_table = fig.add_subplot(gs[2, :])
    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, 1)
    ax_table.axis("off")

    mean_pitch = summary_data.get("mean_pitch_hz", np.nan)
    min_pitch = summary_data.get("min_pitch_hz", np.nan)
    max_pitch = summary_data.get("max_pitch_hz", np.nan)

    if np.isfinite(min_pitch) and np.isfinite(max_pitch) and abs(max_pitch - min_pitch) > 1e-6:
        pitch_info = (
            f"Mean Pitch: {mean_pitch:.2f} Hz\n"
            f"Pitch Range: {min_pitch:.2f} - {max_pitch:.2f} Hz\n"
            f"Range (Notes): {frequency_to_note_name(min_pitch)} - {frequency_to_note_name(max_pitch)}"
        )
    else:
        pitch_info = f"Mean Pitch: {mean_pitch:.2f} Hz\nNote: {frequency_to_note_name(mean_pitch)}"

    settings_text = (
        f"Extent Mode: {summary_data.get('ExtentMode', 'HOE')}\n"
        f"Extent Source: {summary_data.get('ExtentSource', 'raw')}\n"
        f"Resampling: {summary_data.get('ResampleMethod', 'linear')}\n"
        f"Band-pass: {summary_data.get('BandpassLowHz', np.nan):.1f}-{summary_data.get('BandpassHighHz', np.nan):.1f} Hz\n"
        f"Band-pass Order: {summary_data.get('BandpassOrder', np.nan)}\n"
        f"Detection Smooth: {summary_data.get('DetectionSmoothingWindow', np.nan)}\n"
        f"rHE Window: {summary_data.get('RHEWindowSize', np.nan)}"
    )

    unsmoothed_text = (
        f"Mean Rate: {summary_data.get('mean_rate_unsmoothed', np.nan):.2f}\n"
        f"StDev Rate: {summary_data.get('stdev_rate_unsmoothed', np.nan):.2f}\n"
        f"Median Rate: {summary_data.get('median_rate_unsmoothed', np.nan):.2f}\n"
        f"Mean Extent: {summary_data.get('mean_extent_unsmoothed', np.nan):.2f}\n"
        f"StDev Extent: {summary_data.get('stdev_extent_unsmoothed', np.nan):.2f}\n"
        f"Median Extent: {summary_data.get('median_extent_unsmoothed', np.nan):.2f}\n"
        f"Mean RFC: {summary_data.get('mean_rfc_unsmoothed', np.nan):.2f}"
    )

    smoothed_text = (
        f"Mean Rate: {summary_data.get('mean_rate_smooth', np.nan):.2f}\n"
        f"StDev Rate: {summary_data.get('stdev_rate_smooth', np.nan):.2f}\n"
        f"Median Rate: {summary_data.get('median_rate_smooth', np.nan):.2f}\n"
        f"Mean Extent: {summary_data.get('mean_extent_smooth', np.nan):.2f}\n"
        f"StDev Extent: {summary_data.get('stdev_extent_smooth', np.nan):.2f}\n"
        f"Median Extent: {summary_data.get('median_extent_smooth', np.nan):.2f}\n"
        f"Mean RFC: {summary_data.get('mean_rfc_smooth', np.nan):.2f}"
    )

    variability_text = (
        f"CV Rate (Filtered): {summary_data.get('CV_Rate_Filtered_%', cv_rate):.2f}%\n"
        f"CV Extent (Filtered): {summary_data.get('CV_Extent_Filtered_%', cv_extent):.2f}%\n"
        f"CV Rate (NoFilter): {summary_data.get('CV_Rate_NoFilter_%', np.nan):.2f}%\n"
        f"CV Extent (NoFilter): {summary_data.get('CV_Extent_NoFilter_%', np.nan):.2f}%\n"
        f"CV Rate (Smoothed): {summary_data.get('CV_Rate_Filtered_Smoothed_%', cv_rate_smooth):.2f}%\n"
        f"CV Extent (Smoothed): {summary_data.get('CV_Extent_Filtered_Smoothed_%', cv_extent_smooth):.2f}%"
    )

    extra_text = (
        f"Harmonic Used: {summary_data.get('HarmonicUsed', 'N/A')}\n"
        f"Harmonic Frequency: {summary_data.get('HarmonicFrequency', 'N/A')}\n"
        f"SampEn Target: {sampen_target}\n"
        f"SampEn Distance: {sampen_distance}\n"
        f"Global Jitter: {summary_data.get('Global_Jitter', np.nan):.2f}\n"
        f"Local Jitter: {jitter_metrics.get('jitter_local_percent', np.nan):.2f}%\n"
        f"DDP: {jitter_metrics.get('jitter_ddp_percent', np.nan):.2f}%"
    )

    blocks = [
        (0.01, "Analysis Settings", settings_text),
        (0.22, "Unsmoothed Data", unsmoothed_text),
        (0.43, "Smoothed Data", smoothed_text),
        (0.64, "Variability", variability_text),
        (0.82, "Pitch / Other", pitch_info + "\n\n" + extra_text),
    ]

    for x, title_text, block_text in blocks:
        ax_table.text(
            x, 0.92, title_text,
            fontsize=9, fontweight="bold", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"),
        )
        ax_table.text(
            x, 0.75, block_text,
            fontsize=8, ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black"),
        )

    if save_path:
        fig.savefig(save_path, dpi=300)

    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return fig