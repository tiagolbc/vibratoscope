# VibratoScope 2.1.0: corrections and validation record

Author: Tiago Lima Bicalho Cruz

This record lists every analytic change made between the local 2.6 development sources (derived from the published 2.0.2, Zenodo DOI 10.5281/zenodo.20854140) and version 2.1.0. Each entry gives the module, the problem, the evidence, the change, and the option that restores the earlier behaviour where one exists. All numbers come from synthetic signals with known rate, extent and shape. They were analysed with the code in this repository and the checks in `tests/validation_audit_2_1.py`.

## Provenance

1. Published 2.0.2 (Zenodo 10.5281/zenodo.20854140). This is the `main` branch of this repository.
2. Local 2.6 development sources. These add an adaptive Praat floor in User Mode, robust 75th-percentile normalization in `vibrato_dynamics.py` and time-axis repair. They were imported unchanged as the starting point of this branch.
3. Published 2.0.3 (Zenodo 10.5281/zenodo.23670255). Its only analytic change is the Core FM phase-continuity scale (entry C12). The 2.6 sources did not contain it, so it was applied here unchanged.
4. Version 2.1.0. This version contains the corrections below and the port of the cycle model of VibratoScope Web 0.9.9, developed with Peter Pabon.
5. Version 2.1.1. This version adds entry C25 (octave guard for pYIN and REAPER) to 2.1.0. No other analytic code changed.

Core FM weights, caps and labels are unchanged from 2.0.3: dynamic stability 0.25, nonlinear regularity 0.20, phase-slip continuity 0.10 and rolling consistency 0.45.

## Test signals

| Signal set | How it is made |
|---|---|
| Contour signals | F0 contours in cents sampled at 200 Hz, then resampled to the 100 Hz analysis grid: a sinusoid at 5.5 Hz with a 50-cent half-extent; piecewise-linear cycles with a rise fraction of 25 % or 35 %; cos(x) + 0.3 cos(2x); and rate- or extent-modulated variants. |
| Audio signals | Harmonic tones (15 to 20 harmonics, -12 dB per octave) with sinusoidal vibrato: 220 Hz/5.5 Hz/50 cents, 220 Hz/6.5 Hz/100 cents, 440 Hz/6.0 Hz/80 cents and 110 Hz/5.0 Hz/40 cents. The same shapes were also synthesized as WAV files and tracked with Praat. |

## Corrections

### C1. Per-region band-pass edge transients (`gui_pyside6_fixed.py`, `filters.py`, `core.py`)

- **Problem.** The vibrato band-pass was applied separately to each region. Its start-up transients produced spurious extrema near the region edges. On a perfect 5.5 Hz sine, the CV of rate was 1.8 % for the whole file and 3.1 % inside a region of interest.
- **Change.**
  - The contour is filtered once over the whole file and each region takes its slice.
  - `filtfilt` uses odd padding of at least three periods of the low cut-off.
  - `core.exclude_edge_half_cycles` drops half-cycles whose extrema lie within one median vibrato period of a voiced-segment edge (gap > 50 ms). The option is `edge_guard_periods`, default 1.0, and 0 disables it.
  - The number of excluded half-cycles is reported as `EdgeGuard_Excluded_HalfCycles`.
- **Result.** The CV of rate on the same sine is 0.63 % for both the whole file and the region.

### C2. rHE middle line (`core.compute_middle_pitch_line_from_extrema`)

- **Problem.** The intended middle line was a rolling mean of alternating extrema with an odd window. The window therefore held one more extremum of one kind than of the other, which biased rHE by about -18 %.
- **Change.**
  - The middle line is now the mean of two separately interpolated envelopes, one through the peaks and one through the troughs.
  - Each envelope is smoothed with a rolling mean of `round(window/2)` extrema.
- **Result.** rHE is 50.0 cents for a 50-cent sinusoid with drift of 0, 100 and 300 cents/s.

### C3. Praat floor in Research Mode (`gui_pyside6_fixed.py`)

- **Problem.** Research Mode used a fixed 50 Hz floor. Praat's analysis window depends on the floor, and with a 50 Hz floor the extent was reduced by 4 to 6 %. The adaptive two-pass floor (0.75 x the preliminary median F0) reduced it by about 1 %.
- **Change.** The adaptive floor is used in both modes. `praat_fixed_floor=True` restores the fixed floor. The floor and the preliminary median are reported in the summary.
- **Result** (audio signals):

| Signal | Fixed 50 Hz floor | Adaptive floor |
|---|---|---|
| 220 Hz, 5.5 Hz, 50 cents | -4.2 % | -0.5 % |
| 220 Hz, 6.5 Hz, 100 cents | -5.8 % | -0.6 % |
| 440 Hz, 6.0 Hz, 80 cents | -5.0 % | -0.4 % |
| 110 Hz, 5.0 Hz, 40 cents | -3.5 % | -1.3 % |

- **Note.** The Core FM manuscript used the fixed floor of 50.114 Hz. Results from that study are reproduced with `praat_fixed_floor=True`.

### C4. Filtered extent source (`core.detect_vibrato_cycles`)

- **Problem.** With `extent_source='filtered'`, the zero-phase band-pass attenuates the extent near its cut-offs: -10 % at 8 Hz and -48 % at 9 Hz for the default 3-9 Hz band.
- **Change.** A `RuntimeWarning` is emitted, and the help text recommends `raw` for research measurements.

### C5. Sample Entropy template count (`utils.sample_entropy`, `regularity.sample_entropy_acosta`)

- **Problem.** Templates of length m and m+1 were counted over different numbers of starting points. Richman and Moorman (2000) count both over the first N - m points. The difference reached 0.17 for series of 20 to 40 cycles.
- **Change.** Both lengths use N - m templates.

### C6. Dynamic stability weights (`vibrato_dynamics._compute_stability_index`)

- **Problem.** Missing terms were not handled consistently.
- **Change.** The weights are renormalized over the available terms, and NaN is returned when no term is available.

### C7. Raw-contour extremum timing and level for asymmetric vibrato (`cycle_model.py`, `core.detect_vibrato_cycles`)

- **Problem.**
  - Extrema were located on the band-passed detection contour, which is close to a sinusoid. The raw contour was then read at those times.
  - For asymmetric cycles the raw extremum occurs elsewhere, so HoE was underestimated: 34.3 instead of 50 cents with a 25 % rise fraction, and 39.0 with a 35 % rise fraction.
  - Durations followed the symmetric detection contour, so the duration asymmetry could not be measured.
- **Change.** This is a port of the VibratoScope Web 0.9.9 cycle model. It is selected by `extremum_model='shape_adaptive'`, the default; `'detection'` restores 2.0.x.
  1. Each detection extremum is relocated on the raw contour within ±min(55 ms, 0.45 x the distance to the neighbouring extremum). Its time and level are refined with a five-point quartic fit (Newton iterations, accepted within one sample).
  2. Split extrema keep the detection time. These are two separated local extrema of nearly equal level (depth ≥ 0.5 cent, level difference ≤ 35 % of the depth, separation ≥ 0.2 of the extremum spacing).
  3. *Desktop addition.* Flat raw extrema also keep the detection time. An extremum is flat when its raw level at the detection time is within 2 % of the local peak-to-trough excursion. On the 100 Hz grid the double trough of cos(x) + 0.3 cos(2x) is often not resolved as two local minima. Without this rule the raw time alternated between the two minima, giving a complete-cycle CV of rate of 9.4 %. With the rule the CV is 0.36 %.
  4. Raw times are used only when the contour is asymmetric. The test is: at least 8 complete cycles, and a median absolute amplitude or duration asymmetry above 5 %. Otherwise the detection times are kept and the levels are read from the raw contour at those times.
  5. Half-cycles are rejected in three cases: they cross a run of missing F0 longer than 20 ms; the peak level does not exceed the trough level; or the times are not increasing. Their extent is returned as NaN, and `filter_vibrato_cycles` removes them.
- **Result** (Praat adaptive floor, WAV files, region 0.3 to 2.9 s; web values from Web 0.9.9 on the same files):

| Shape (true rate 5.5 Hz, half-extent 50 c) | 2.0.2 rate / HoE | 2.1.0 rate / HoE | 2.1.0 CV of rate | Web 0.9.9 rate / HoE |
|---|---|---|---|---|
| Sinusoid | 5.475 / 49.7 | 5.501 / 49.8 | 0.36 % | 5.500 / 50.0 |
| Rise 25 % | 5.442 / 34.3 | 5.503 / 47.1 | 0.43 % | 5.500 / 47.1 |
| Rise 35 % | 5.440 / 39.0 | 5.499 / 46.9 | 0.39 % | 5.500 / 47.1 |
| cos(x) + 0.3 cos(2x) | 5.449 / 49.7 | 5.501 / 50.3 | 0.36 % | 5.500 / 50.4 |

- **Note.** The remaining HoE deficit for the piecewise-linear shapes (about -6 %) is the same in the web version. It comes from the rounding of the sharp corners by the pitch tracker and the 100 Hz grid.
- **Limitation.** Half-cycles are still screened with the half-cycle rate limits (2 to 15 Hz). A rise or fall shorter than about 33 ms (for example a rise fraction below about 18 % at 5.5 Hz) is therefore removed. Complete cycles that contain it are lost.

### C8. Complete-cycle rate, variability and shape (`cycle_model.py`, `gui_pyside6_fixed.py`)

- **Problem.**
  - Rate was the mean of 1/(2 x half-cycle duration).
  - When rise and fall durations differ, this is biased upward even for a perfectly periodic contour, and its variability does not reflect cycle-to-cycle change.
  - With raw extremum times and a 25 % rise fraction, the half-cycle rate was 6.60 Hz and its CV 43.9 %, for a true rate of 5.5 Hz.
- **Change.**
  - **Complete-cycle windows.** Rate, half-extent, CV and shape are measured on complete-cycle windows between same-kind extrema. The windows advance by one half-cycle and overlap.
  - **New fields:**
    - `FullCycle_Rate_Hz`, `FullCycle_Rate_CV_percent`, `FullCycle_HalfExtent_cents`, `FullCycle_HalfExtent_CV_percent`.
    - `FullCycle_Period_Jitter_SameAnchor_percent` and `FullCycle_Extent_Shimmer_SameAnchor_percent`: mean absolute difference of consecutive non-overlapping peak-anchored or trough-anchored periods (or full extents), divided by their mean. They are computed separately for each anchor and then averaged.
    - `Shape_Upper_Extent_cents`, `Shape_Lower_Extent_cents`, `Shape_Amplitude_Asymmetry_percent` (positive when the upper excursion is larger), `Shape_Duration_Asymmetry_percent` (positive when the rise is longer), `Shape_Contour_Skewness` and `Shape_Cycle_MAD_cents`. These are computed from the contour detrended by the secant through the same-kind endpoints, with exact moments of the piecewise-linear contour.
  - **Per-cycle table.** The per-cycle values are written to `*_full_cycle_data.csv`.
  - **Primary rate.** The complete-cycle rate is now the primary rate (`mean_rate_unsmoothed`, `stdev_rate_unsmoothed`, `median_rate_unsmoothed`, `Global_CV_Rate_%`). The half-cycle values are kept as `HalfCycle_*`. `primary_rate_definition='half_cycle'` restores 2.0.x.
- **Result.** Complete-cycle rate is 5.499 to 5.503 Hz for every shape above, with CV of rate 0.36 to 0.43 %. The duration asymmetry is -42.4 % for the 25 % rise (nominal -50 %) and -25.4 % for the 35 % rise (nominal -30 %).

### C9. Naming of half-cycle duration variability (`gui_pyside6_fixed.py`)

- **Problem.** The region field `Jitter` and the summary field `Global_Jitter` are the coefficient of variation of half-cycle durations, expressed as a fraction. They are not a cycle-to-cycle jitter.
- **Change.**
  - `CV_HalfCycleDuration_%` reports the same quantity in percent, under a correct name.
  - The old fields are kept for compatibility with 2.0.x exports.
  - Cycle-to-cycle period perturbation is given by `FullCycle_Period_Jitter_SameAnchor_percent`.

### C10. pYIN frame length (`pitch.extract_pitch_with_yin`)

- **Problem.**
  - The frame was fixed at 2048 samples (93 ms at 22.05 kHz).
  - pYIN integrates over the frame, so it low-pass filters the F0 contour. The extent was reduced by about 33 % (5.5 Hz, 50 c) and 45 % (6.5 Hz, 100 c).
  - The audit range over the test set was -28 to -45 %.
- **Change.**
  - A preliminary pass raises the search floor to 0.75 x the median F0.
  - The frame is the smallest power of two holding two periods of that floor, with a minimum of 512 samples. With an integer `frame_length`, the frame stays fixed as in 2.0.x.
  - The frame and floor are reported as `PYIN_FrameLength_s` and `PYIN_SearchFloor_Hz`.
- **Result.** Extent bias is -2.1 % (220 Hz, 5.5 Hz, 50 c), -3.4 % (220 Hz, 6.5 Hz, 100 c), -3.6 % (440 Hz, 6.0 Hz, 80 c) and -8.7 % (110 Hz, 5.0 Hz, 40 c). At low F0 the longer frame required by the floor still attenuates the contour.

### C11. Spectral trackers: quantization and window length (`pitch.py`, `sfeeds.py`)

- **Problem.** HPS, the harmonic fallback and SFEEDS returned bin-centre frequencies. At 220 Hz the zero-padded HPS bin of 6.25 Hz is about 49 cents, the harmonic-fallback bin of 10.8 Hz is about 84 cents and the 6 Hz Ltas bin is about 47 cents. Extent errors ranged from -36 % to +24 %.
- **Change.**
  - **HPS:** parabolic interpolation of the log-HPS peak. The subharmonic correction uses quadratic interpolation of the log-magnitude peak (Smith and Serra, 1987).
  - **Harmonic fallback:**
    - The 2.0.x analysis window was 93 ms. It is now a 1024-sample Hann window (46 ms) zero-padded to 4096 points.
    - The hop is 5 ms (2.0.x: 23 ms).
    - The peak is located by quadratic interpolation.
    - The search half-width is the larger of the 2.0.x width in Hz and ±150 cents.
  - **SFEEDS:** parabolic interpolation in the Ltas maximum queries.
- **Result** (extent bias, audio signals):

| Tracker | 220/5.5/50 | 220/6.5/100 | 440/6.0/80 | 110/5.0/40 |
|---|---|---|---|---|
| HPS | -3.0 % | -4.3 % | -4.2 % | -4.4 % |
| Harmonic fallback | -3.5 % | -4.9 % | -4.2 % | -3.0 % |
| SFEEDS | -13.5 % | -19.0 % | -16.1 % | -11.6 % |

- **Remaining limitation.** SFEEDS analyses 0.1 s Gaussian frames, which attenuates vibrato extent. This frame belongs to the method's parameters and was not changed, so SFEEDS is not recommended for extent measurement.

### C12. Core FM phase-continuity scale (`vibrato_integrated_regularity.py`), from 2.0.3

- **Problem.** The phase-slip continuity index from `vibrato_dynamics` is on a 0-100 scale. Values of 1 or less were treated as fractions and multiplied by 100. The fallback continuity was returned on a 0-1 scale.
- **Change.** The 2.0.3 patch was applied unchanged. Native values are clipped to 0-100, the fallback is expressed in percent, and legacy 0-1 inputs require `phase_continuity_input_scale='fraction'`.
- **Verification.** The 2.0.3 regression script passes all 37 checks.

### C13. Web 0.9.9 Core FM as a separate index (`web_corefm.py`)

- **Decision.** Tiago chose to keep the published 2.0.3 Core FM (`Integrated_*` fields) unchanged as the primary index and to report the web 0.9.9 index separately as `CoreFM_Web099`, with its components and label.
- **Port.** The port reproduces:
  - the stable core and fragmentation rule;
  - the SampEn with a quarter-period delay, scored as the excess over a periodic four-harmonic reference;
  - the analytic-phase continuity with a one-period residual and a π/4 threshold;
  - the rolling consistency;
  - the weights 0.25/0.20/0.10/0.45 and the labels at 80/65/50.
- **Comparison** (desktop full-cycle windows, native Praat track):

| File | 2.0.3 Core FM | CoreFM_Web099 | Web 0.9.9 application |
|---|---|---|---|
| Sinusoid 5.5 Hz/50 c | 92.6 | 99.4 | 100 |
| Rise 25 % | 58.1 | 98.7 | 99.9 |
| Rise 35 % | 71.9 | 98.8 | 99.9 |
| cos(x) + 0.3 cos(2x) | 64.2 | 99.4 | 99.9 |
| Rate-modulated | 88.5 | 90.6 | 90.8 |
| Extent-modulated | 83.5 | 84.0 | 84.3 |
| Sinusoid 6.5 Hz/100 c | 89.8 | 99.6 | 100 |

  The remaining differences (≤ 1.2 points) come from measuring the cycles on the 100 Hz desktop grid.
- **Interpretation.** The two indices are not interchangeable. The 2.0.3 index penalizes a fixed asymmetric shape (entry E2 of the audit), whereas the web index does not.

### C14. Shape codebook (`cycle_model.shape_codebook`)

This is a port of the Web 0.9.9 codebook.

- **Method.**
  - Each complete cycle is described by harmonics 1 to 4 of its endpoint-detrended contour, aligned on the phase of the fundamental and scaled to unit norm.
  - One-shape and two-shape models are compared using the k1 error, the k2 gain and the k2 transition entropy.
  - Patterns: single repeated shape; two shapes in predictable order; two shapes in unpredictable order; variable shape.
- **Results.** A fixed 25 % rise shape is classified as a single repeated shape (k1 error 1.3 %). Shapes that alternate strictly between 30 % and 70 % rise are classified as two shapes in predictable order (k2 gain 90 %, transition entropy 0.27 bit).
- **Thresholds.** The thresholds are those of the web version and are descriptive.

### C15. Regularity module and batch PCA (`regularity.py`)

- **Verification.**
  - `sample_entropy_acosta` equals an independent Richman-Moorman implementation to machine precision.
  - The batch PCA equals scikit-learn PCA on the z-scored features: eigenvalues, explained variance and loadings agree up to sign, with differences below 1e-14.
- **Change.**
  - **Before.** Each SVD component had an arbitrary sign, so PC scores could flip between batches or library versions.
  - **After.** The loading with the largest absolute value is made positive. This is the scikit-learn `svd_flip` convention applied to components.
- **Result on a periodic 5.5 Hz/50 c contour.**

| Measure | Value |
|---|---|
| Rate | 5.50 Hz |
| Half-extent | 50.0 c |
| Local jitter | 0.01 % |
| SampEn | 0.12 |
| DET | 1.00 |
| L | 21.6 |

- **Limitations, not changed.**
  - The adaptive ε is chosen on a 0.05 grid. The achieved recurrence rate is therefore 0.048 to 0.054 rather than exactly 0.05.
  - No Theiler window is applied beyond the main diagonal. Smooth contours sampled at 100 Hz therefore have high DET partly because of tangential motion (Marwan et al., 2007).
  - The preliminary regularity index is a heuristic and not the published PCA model.

### C16. AM/FM coupling (`vibrato_source_filter_amfm.py`, `vibrato_dynamics.py`)

- **Test signals.** Synthetic harmonic tones at 220 Hz with 5.5 Hz/50 c FM:
  - no AM;
  - common (source) AM of ±20 %, delayed by 0 or 40 ms;
  - a single resonance (700 Hz, 80 Hz bandwidth) with no source AM.
- **Harmonic amplitude estimation.**
  - **Problem.** Harmonic amplitudes were read by linear interpolation of the STFT magnitude at h x f0. The value then depended on the harmonic's position between bins. FM alone produced spurious harmonic-specific AM, and pure common AM was classified as "mixed filter and residual".
  - **Change.** The amplitude is read at the quadratically interpolated log-magnitude peak of a 4x zero-padded STFT.
  - **Result.** Pure common AM is now classified as "mostly residual or unexplained"; its harmonic-specific fraction fell from 0.26 to 0.12.
- **Spectral envelope for the predicted filter AM.**
  - **Problem.** The envelope binned all harmonic samples on a fine grid, and the bins between harmonics were empty. The envelope was therefore a staircase whose slope at each harmonic was near zero. The predicted filter AM explained 1 to 2 % of the AM produced by the resonance.
  - **Change.** The envelope is sampled once per harmonic, and its slope is taken between neighbouring harmonics. The predicted per-harmonic AM now has the observed sign and magnitude (correlation 0.6 to 1.0 for harmonics away from the resonance peak).
- **Lag convention.**
  - **Problem.**
    - The time lag was negative when AM followed FM: a 40 ms delay was reported as -40 ms. This contradicted the sign of the phase lag, which was positive when AM follows FM.
    - Missing samples were removed before correlating, which misaligned the two series.
    - The search range (±0.25 s) exceeded half a vibrato period.
  - **Change.**
    - Both modules use one convention: positive values mean that AM follows FM.
    - The lag is computed on time-aligned series.
    - The search is limited to half the dominant FM period.
  - **Result.** A 40 ms delay gives +0.040 s in both modules and a phase lag of 79.6° (expected 79.2°).
- **Remaining limitations.**
  - The prediction assumes that harmonic levels depend on frequency only. A source spectral tilt defined per harmonic number is therefore partly attributed to the filter.
  - A resonance narrower than the harmonic spacing is not represented.
  - A filter can produce common-mode AM when all harmonics lie on the same skirt. The classification heuristic therefore cannot separate source and filter mechanisms unequivocally, and the module remains experimental.

### C17. Research Profile (`research_profile.py`)

- **Rate.**
  - **Problem.** Rate was 1/(2 x half-cycle duration). For a periodic contour with a 25 % rise fraction this gave 5.98 Hz (true 5.5) with a CV of 28.9 %, no steady core was found, and the profile was labelled "fragmented multiphase".
  - **Change.** Rate is now the reciprocal of the complete period(s) between same-kind extrema that contain the half-cycle.
  - **Result.** 5.50 Hz, with a CV of 0.43 %.
- **Steady core under drift.**
  - **Problem.** Under a 200 cents/s drift, the HoE of rising and falling half-cycles alternated (41/59 cents). The local CV was near 20 %, so a steady vibrato had no steady core.
  - **Change.** The steadiness test uses the mean of adjacent half-cycles, which cancels a linear drift.
- **Rate trend labels.**
  - **Problem.** Rate trends used a plateau floor of 3.0 and a strong slope of 6.0 per second, values meant for cents. As a result, a rate rise from 5 to 7 Hz was labelled "steady plateau".
  - **Change.**
    - Rate thresholds are now in Hz: a plateau floor of 0.2 Hz and a strong slope of 0.25 Hz/s.
    - A strong monotonic change is tested before the plateau rule.
  - **Result.** The rise from 5 to 7 Hz is now labelled "monotonic increase".
- **Note.** The overall profile label still follows the extent trend.
- **Remaining limitation.** The Research Profile reads extrema on its own 2-15 Hz component, so HoE for the 25 % rise shape is 43.2 cents (core pipeline: 47.1).

### C18. Dynamics: stable-region statistics (`vibrato_dynamics.py`)

- **Problem 1: shape ripple.** The dynamic rate and extent are the instantaneous frequency and envelope of the analytic signal. For a periodic but non-sinusoidal contour, both oscillate at the vibrato rate. The Savitzky-Golay smoothers (161 ms and 121 ms) kept part of that ripple. For cos(x) + 0.3 cos(2x) at 5.5 Hz, the stable CV of rate was 15.7 %, the CV of extent 18.7 % and the stability index 48.6, although the contour is perfectly periodic.
- **Problem 2: edge transients.** The analytic signal has transients within about two vibrato cycles of the excerpt edges. These samples entered the stable-region statistics. For a pure 5.5 Hz sinusoid (3 s), the stable CV of rate was 4.2 % and the stability index 85.6.
- **Change.**
  - Rate and extent tracks are additionally smoothed by a centred moving average of one vibrato period. The period comes from the median instantaneous rate of the central half of the excerpt.
  - Stable-region statistics exclude the edge guard (two cycles, at least 0.18 s), which was already used for onset and release detection, whenever at least `min_stable_duration_s` of interior samples remain.
- **Result.**
  - Pure sinusoid: rate 5.503 Hz, CV of rate 0.49 %, CV of extent 0.73 %, stability index 97.7.
  - cos(x) + 0.3 cos(2x): CV of rate 1.39 %, CV of extent 1.82 %, stability index 94.3.
  - Onset (0.69 s) and steady-start times of a synthetic episode were unchanged.
- **Definition note.** Dynamic extent is the amplitude of the band-limited analytic envelope. For a non-sinusoidal shape it follows the fundamental of the modulation: 40.5 cents for a triangle with a 50-cent half-extent (8/π² x 50).

### C19. Dynamics: rate of frequency change (`vibrato_dynamics.py`)

- **Problem.** RFC was smoothed with the 161 ms rate window, about one vibrato period. For a 5.5 Hz, 50-cent sinusoid, mean |RFC| was 872 cents/s (true 4 x 50 x 5.5 = 1100) and peak |RFC| 1376 cents/s (true 1728), both about -20 %. For a contour with a 25 % rise fraction, the rise/fall RFC symmetry was 92.9 % (true 33 %).
- **Change.** RFC is the derivative of the vibrato component, corrected by the known gain of the preprocessing chain at the local rate, without further smoothing.
- **Result.** Mean |RFC| 1079 cents/s (-1.9 %), peak 1697 cents/s (-1.8 %). The rise/fall symmetry for the 25 % rise is 54.6 %.
- **Remaining limitation.** The 2-15 Hz band-pass removes harmonics of strongly asymmetric shapes, so rise/fall RFC symmetry remains biased towards 100 %.
- **Definition note.** `Dynamics_StableCVRFC_%` is the CV of instantaneous |RFC| samples. It describes the waveform, not cycle-to-cycle stability: it equals 48.3 % for any pure sinusoid.

### C20. Dynamics: phase-slip detection (`vibrato_dynamics.py`)

- **Problem.** Slips were counted where the raw instantaneous rate departed from the smoothed rate by more than max(2 Hz, 50 %). For periodic non-sinusoidal shapes, the raw rate oscillates within each cycle, which produced false slips: one slip and continuity 95.9 for the 25 % rise shape. A half-cycle phase jump in a sinusoid was not detected.
- **Change.**
  - The raw rate is averaged over one vibrato period. This keeps the phase advance of each cycle, which a slip changes, and removes within-cycle ripple.
  - The reference is a running median of that averaged rate over five periods.
  - Edge-guard samples are excluded.
  - The relative threshold is 0.40 (was 0.50), because a half-cycle slip raises the one-period mean rate by exactly 50 %.
- **Result.**
  - Sinusoid, cos(x) + 0.3 cos(2x) and the 25 % rise: 0 slips, continuity 99.1 to 99.9.
  - Half-cycle phase jump: 1 slip, continuity 78.2.
  - A 0.2 s rate stall: 1 slip, continuity 68.5.
  - Smooth rate jitter: 0 slips.

### C21. Core FM definition: 2.0.3 and period-synchronous (`vibrato_dynamics.py`, `gui_pyside6_fixed.py`)

The published Core FM index is computed by the integrated-regularity layer from a dynamics result, so C18-C20 would change it. To keep the published 2.0.3 Core FM unchanged, the GUI computes the integrated layer from a second dynamics run with `DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS`. All `Integrated_*` outputs therefore keep the 2.0.3 definitions, and the `Dynamics_*` outputs use the 2.1.0 definitions. On four synthetic contours and seven synthetic WAV files, every integrated output, including `Integrated_CoreFMRegularityIndex`, is identical to the value before C18-C20. GUI option: `corefm_2_0_3_compatibility` (default True). This preserves the published values; it does not validate the 2.0.3 definition. The Core FM verification found that the same within-cycle ripple (C18) lowers the 2.0.3 Core FM for periodic non-sinusoidal vibrato (48-75 against 94-97 for sines). The author adopted the corrected definition (2026-12-09), so from 2.1.0 the default is `corefm_definition = "2.0.3+period_sync"`:
  - weights, caps and labels are unchanged;
  - in the dynamics run that feeds the integrated layer, dynamic rate and extent are centred one-period moving averages of the raw analytic rate and the gain-corrected envelope. Here n = max(3, round(fs / median rate)), using valid positive rates, with edge-value padding;
  - phase-slip continuity still uses the Savitzky-Golay rate as in 2.0.3.

  Core FM values (2.0.3, then 2.1.0) on 3 s contours:
  - sine: 91.86, then 95.71;
  - cos(x) + 0.3 cos(2x): 55.49, then 92.91;
  - 25 % rise: 48.70, then 93.75.

  On the manuscript benchmark, the Core FM verification reports:
  - synthetic set (216 WAV files): Spearman rho 0.722, then 0.751; AUC 0.998, then 1.000;
  - periodic set (168 signals): minimum 92.34, then 95.51.

  Set `corefm_definition = "2.0.3"` to reproduce the published values.

### C22. Modulation shape: frequency grid and asymmetry (`vibrato_modulation_shape.py`)

- **Problem 1: frequency grid.** The spectrum was computed on a grid of floor((t1 - t0) x fs) + 1 samples spread with `linspace`. When the product fell just below an integer in floating point (for example 2.99 x 100 = 298.999...), one sample was lost and the grid was stretched. The dominant modulation frequency was 5.518 Hz for a 5.5 Hz sinusoid (+0.34 %), and this bias was present in GUI analyses.
- **Problem 2: asymmetry.** Asymmetry descriptors were computed on the whole residual contour, including partial cycles, on the 100 Hz grid. For a pure sinusoid this gave a positive/negative asymmetry of 3.4 %.
- **Change.**
  - The grid now has exact 1/fs spacing, and the dominant peak is refined by quadratic interpolation of log power (Smith & Serra, 1987).
  - Asymmetry is computed over the complete cycles only, on a ten-times finer cubic grid.
- **Result.**
  - The dominant frequency is exact (within 0.001 Hz) at 4.1, 5.5 and 7.7 Hz.
  - Positive/negative asymmetry is 0.58 % for a sinusoid. For cos(x) + 0.3 cos(2x) it is 35.9 %, with a crest/trough asymmetry of 55.7 % (analytic 58 %).
- **Definition notes.**
  - `ModShape_DominantPowerFraction` is the power in one bin of a zero-padded spectrum (about 0.05 for a pure sinusoid) and is not used for classification. The band fraction `ModShape_DominantBandPowerFraction` is the interpretable measure.
  - Spectral descriptors also respond to rate jitter: a sinusoid with smooth rate jitter is labelled `multicomponent_organized`.

### C23. Complexity panel: missing values (`vibrato_complexity.py`)

- **Problem.** Missing components were drawn at mid-scale (0.5) in both radar charts. A missing regularity index was shown as "0.0 / 100".
- **Change.** Missing components are drawn at zero and labelled "n/a". The regularity bar reads "N/A".
- **Note.** The module is display-only and computes no new measures.

### C24. Analysis Options dialog: yes/no options reset to "no" (`gui_pyside6_fixed.py`)

- **Problem.** Yes/no options are stored as booleans. When the dialog opened, it looked for the text "True" among the items "no" and "yes", found none and showed the first item, "no". Research Mode opens the dialog again before each analysis, so confirming it switched off source-filter AM/FM, the Research Profile and modulation shape, even after the user had enabled them. In 2.1.0 before this fix, these modules therefore ran only if the user selected "yes" again in the dialog shown at analysis time.
- **Change.** Boolean values are shown as "yes" or "no" when the dialog opens.
- **Result.** With the three modules enabled, reopening and confirming the dialog keeps them enabled; with them disabled, they stay disabled. No analysis code changed.

### C25. Octave guard for pYIN and REAPER, added in 2.1.1 (`pitch.py`, `gui_pyside6_fixed.py`)

- **Problem.**
  - With the default search range of 50 to 1,500 Hz, pYIN followed the second or third harmonic of two baritone notes of the singing set (medians of 432 Hz and 1,036 Hz, where Praat gave 215 Hz and 353 Hz). REAPER followed subharmonics of the synthetic /i/ at C4 (median of 65 Hz for a 262 Hz voice) and jumped by an octave in 3 to 25 % of the frames of six sung notes.
  - The adaptive pYIN floor of C10 is 0.75 x the median of the preliminary pass. When that pass was on a harmonic, the floor was placed above the true F0 (313 Hz and 750 Hz for the two notes), so the second pass could not return to the fundamental.
  - The jumps of the contour were measured as vibrato. Rate errors reached +2.4 Hz and half-extent errors +169 cents, and the summary status was "ok".
- **Change.**
  - `pitch.estimate_f0_anchor` returns a coarse reference contour: the Praat autocorrelation pitch of the same samples, with the same floor and ceiling. Frames more than 400 cents from its running median of 0.25 s are removed. This contour is used for the octave only, never for a measurement.
  - After the first pass of pYIN or REAPER, the fraction of voiced frames more than 400 cents from the reference is computed. If it is 2 % or less, the first pass is returned unchanged.
  - Otherwise the tracker is run again in a range around the reference (`pitch._octave_guard_range`). With `low` and `high` the extremes of the reference, the floor is the geometric mean of `low` and `0.75 x high`, and the ceiling is the geometric mean of `high` and `1.5 x low`. For a sustained note this is about 250 cents below and 350 cents above the contour, which excludes the ratios 1/2, 2/3, 3/4, 3/2 and 2. The second pass is kept when it has at least half as many voiced frames as the first and fewer frames away from the reference.
  - The summary reports `F0_OctaveGuard_Status` (`agrees`, `corrected`, `unresolved`, `no_reference`, `disabled`, or `not_applicable` for the other trackers), the reference median, the fraction of frames away from the reference before and after, and the search range used.
  - `f0_octave_guard=False` in the analysis options, or `octave_guard=False` in the two functions, returns the first pass as before.
- **Result.** MADDE set (27 files) and singing set (16 notes), 22.05 kHz, range 50 to 1,500 Hz:
  - pYIN: 41 contours agree with the reference and are bit-identical to the first pass. The two baritone notes are corrected (medians of 215 Hz and 353 Hz; frames away from the reference 100 % before, 0 % after).
  - REAPER: 34 contours agree and are bit-identical. Eight are corrected (two synthetic /i/ at C4 and six sung notes; frames away from the reference 3 to 93 % before, 0 % after). One, the synthetic /i/ at C4 with 5 Hz vibrato, is `unresolved`: in the narrower range REAPER marks 82 % of the frames unvoiced, so the first pass is returned and flagged.
- **Effect on the complete measurement** (same 43 files, User Mode pipeline, archived regions; 172 estimator-file combinations):
  - Praat and HPS: all 86 measurements are identical to 2.1.0.
  - pYIN: 41 measurements are identical. For the two baritone notes, the rate difference from the reference changed from +2.42 Hz to +0.01 Hz and from +0.06 Hz to +0.12 Hz.
  - REAPER: 34 measurements are identical. The largest absolute rate error in the synthetic set fell from 1.39 Hz to 0.27 Hz and the largest half-extent error from 169 cents to 48 cents, after exclusion of the unresolved file. One corrected sung note has fewer than two complete cycles and falls back to the half-cycle rate.
- **Limits.**
  - The guard depends on the Praat contour. If Praat and the tracker follow the same harmonic, no error is detected. In a synthetic voice at 349 Hz with the fundamental 26 dB below the third harmonic, Praat and pYIN both followed the third harmonic for a 100-cent vibrato. With the fundamental 20 dB below, Praat followed the fundamental in all cases tested (30 and 100 cents, 1 to 4 s).
  - The guard removes octave errors only. In the two corrected synthetic /i/ at C4, about 6 % of the REAPER frames still deviate by up to 190 cents from the Praat contour in isolated frames, inside the narrower range. Half-extent from REAPER remains unreliable for these signals.
  - REAPER returns F0 in steps of one sample period of its internal rate. At C5 the steps are about 41 cents (512.8, 525.0 and 537.8 Hz), with the audio at 22.05 kHz or at 44.1 kHz. This is unchanged.

## Open suggestion (not adopted)

- **Dynamic-extent gain compensation near the band edge** (`vibrato_dynamics._dynamic_extent_preprocessing_gain`). Near the 2 Hz edge of the band-pass, the dynamic extent is divided by the filter gain. The only lower limit on that gain is `dynamic_extent_gain_floor` = 0.15, so extent can be amplified up to 6.7 times. In the Core FM real-note corpus (906 notes), three notes have a median dynamic extent above 200 cents, and one is above 1,300 cents. A higher floor, for example 0.25, would limit this. This is not a confirmed error in Core FM, and the default is unchanged pending validation on real notes.

## New diagnostic: F0 noise floor (`f0_noise_floor.py`)

This is a port of the Web 0.9.9 diagnostic.

1. The native F0 track, in cents, is high-pass filtered above 50 Hz, or above 25 Hz when the frame rate is below 125 Hz. The filter is two forward-backward passes of a second-order Butterworth section.
2. The robust SD of the residual (1.4826 x MAD) is divided by the square root of the white-noise power fraction passed by the filter, which is the mean of |H|^8.

The SD is reported as `F0NoiseFloor_SD_cents`, its ratio to the mean half-extent as `F0NoiseFloor_Ratio_to_HalfExtent_%`, and a level of low, moderate (≥ 2.5 %) or high (≥ 6 %). On a 5.5 Hz vibrato contour with added white noise of SD 2 cents, the mean estimate over 20 realizations is 1.96 cents. The thresholds are those of the web version. They are descriptive and have not been validated against perceptual or physiological criteria.

## Regression checks

- `tests/validation_suite.py`: the 8 checks from 2.0.2 still pass.
- `tests/validation_audit_2_1.py`: 22 checks cover the following:
  - sine rate and CV after the edge guard;
  - extent, rate, CV, same-anchor jitter and duration asymmetry for the 25 % rise;
  - split-trough timing;
  - rHE under drift;
  - the 20 ms gap rule;
  - the SampEn template count;
  - the Core FM phase scale;
  - pYIN and harmonic-fallback extent;
  - the noise-floor estimator;
  - the shape codebook;
  - the web Core FM for an asymmetric shape;
  - AM/FM lag and labels;
  - the PCA reference;
  - Research Profile rate, drift and rate trend;
  - dynamics statistics, RFC and phase slips (C18-C20);
  - the 2.0.3 dynamics compatibility options and the period-synchronous Core FM (C21);
  - modulation-shape frequency and asymmetry (C22);
  - yes/no options kept when the Analysis Options dialog is reopened (C24);
  - the octave-guard rule and range, and pYIN on a voice with a dominant third harmonic (C25).

## Options that restore earlier behaviour

| Option | Default | Earlier behaviour |
|---|---|---|
| `extremum_model` | `shape_adaptive` | `detection` |
| `primary_rate_definition` | `full_cycle` | `half_cycle` |
| `edge_guard_periods` | 1.0 | 0 |
| `praat_fixed_floor` | False | True |
| `extract_pitch_with_yin(frame_length=...)` | automatic | 2048 |
| `f0_octave_guard` (pYIN, REAPER; 2.1.1) | True | False |
| `cycle_synchronous_smoothing` (dynamics) | True | False |
| `stable_stats_exclude_edge_guard` (dynamics) | True | False |
| `rfc_within_cycle` (dynamics) | True | False |
| `phase_slip_relative_deviation` (dynamics) | 0.40 | 0.50 |
| `corefm_definition` (GUI) | `2.0.3+period_sync` | `2.0.3` |
| `interpolate_dominant_peak` (modulation shape) | True | False |
| `asymmetry_complete_cycles_only` (modulation shape) | True | False |

## References

- Richman, J. S., & Moorman, J. R. (2000). Physiological time-series analysis using approximate entropy and sample entropy. *American Journal of Physiology - Heart and Circulatory Physiology*, 278(6), H2039-H2049.
- Smith, J. O., & Serra, X. (1987). PARSHL: An analysis/synthesis program for non-harmonic sounds based on a sinusoidal representation. *Proceedings of the International Computer Music Conference*.
- Marwan, N., Romano, M. C., Thiel, M., & Kurths, J. (2007). Recurrence plots for the analysis of complex systems. *Physics Reports*, 438(5-6), 237-329.
- Smith, J. O. (2011). *Spectral Audio Signal Processing*. W3K Publishing.
