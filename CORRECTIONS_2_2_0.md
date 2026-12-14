# VibratoScope 2.2.0 - corrections after the audit of the regularity modules

Author: Tiago Lima Bicalho Cruz

Version 2.2.0 corrects the defects confirmed in the audit of the modules beyond rate and half-extent (cycle measures, nonlinear regularity, Core FM, dynamics, modulation shape, source-filter AM/FM, Research Profile). A defect was counted only when a numeric test, calling the function of version 2.1.1 with a synthetic signal of known truth, returned the wrong number. Each correction has a regression test in `tests/audit_2_2_*.py`.

The corrections were made in place: the names of the exported values are kept, and several values change. Results of 2.2.0 are not comparable with those of 2.1.1 for the values listed under "Values that change".

## Values that change

| Value | Change |
|---|---|
| Primary rate and half-extent (full cycle) | The primary rate is the reciprocal of the mean period of the complete cycles (2.1.x: mean of the per-cycle rates; identical for regular vibrato). Extrema are timed on the contour low-passed at 20 Hz and read on the unfiltered contour; half-cycles next to an interruption or onset are excluded; the outlier filter keeps deep, repeating excursions. Clean synthetic vowels: median change below 0.004 Hz and 0.1 cent. Singing excerpts: see "Benchmark of the published measurements". |
| Jitter, shimmer and CV of cycles | Cycle-to-cycle values from same-kind extrema; no differences across gaps or region boundaries; SD with ddof = 1 throughout. `Global_Jitter` and `Jitter` (region table) are cycle-to-cycle jitter; the former value is `CV_HalfCycleDuration_%`. |
| `Regularity_SampEn`, `Regularity_DET`, `Regularity_L`, `Regularity_Index` | Computed on a detrended series with 16 points per vibrato period, where vibrato is present. `Regularity_L` is in vibrato periods (maximum 3). The index is not reported below 5 cycles. |
| `Integrated_CoreFMRegularityIndex` (Core FM) | Default definition is "2.2": corrected dynamics and components, no reweighting of missing components, no score without vibrato, each selected region scored on its own, variability measured about a slow trend. `corefm_definition = "2.0.3"` or `"2.0.3+period_sync"` reproduces the earlier definitions. |
| `Integrated_ExtendedVibratoOrganizationIndex`, `Integrated_RegularityIndex` | Equal to Core FM. Excursion balance and AM/FM phase locking are descriptors and are in no index. |
| `CoreFM_Web099` | Same corrections as the desktop index; it no longer equals the values of the web application 0.9.9. |
| `Dynamics_*` | Onset, release, fragmentation, drift, dynamic range, initial phase, phase slips and stability index follow corrected definitions (Part 2). `Dynamics_FragmentationIndex` measures interruptions only. |
| `ModShape_*` | Harmonic content in a band that keeps harmonics 2 and 3; signed asymmetries; power fractions independent of zero padding (Part 4). |
| `SFAMFM_*` | F0 and audio on one time origin; harmonics demodulated along h x F0; coupling at 1x and 2x the vibrato rate; explained variance is a variance fraction (Part 5). |
| `Research_*`, `Profile_*` | Variability is tested before envelope shape; counts are full cycles; short excerpts return `uncertain_short_excerpt` (Part 5). |

## New experimental output

`vibrato_periodicity.py` adds a cycle-to-cycle periodicity index (keys `Periodicity_*`, Research Mode only), described in Part 6. It is experimental, replaces no value and has not been validated against listener judgements.

## Changes in the interface file (`gui_pyside6_fixed.py`)

- **Time origin.** The F0 track of a whole file starts at its first valid frame; the audio passed to the dynamics module now starts at the same instant, and the source-filter module receives the offset. For selected regions, time zero of each region is its first audio sample.
- **Regions.** The regularity layer receives the original time stamps, so region boundaries and unvoiced gaps are not spliced. Core FM scores each selected region on its own and combines them by duration.
- **Core FM definition.** `corefm_definition` defaults to "2.2". `corefm_2_0_3_compatibility = False` also selects "2.2".
- **Jitter.** The jitter metrics of the final report come from complete cycles (`full_cycle_jitter_metrics`), not from doubled half-cycle durations. Region statistics report full-cycle rate, SD, median and CV when two or more complete cycles exist; the half-cycle values are kept as `HalfCycle_Avg_Rate_Hz` and `HalfCycle_CV_Rate_%`.
- **Outlier filter.** Called with the time axis.
- **Placeholders.** The empty modulation-shape summary has the keys of a real run. New Core FM keys are in the default summary and in the averaged table.
- **Console.** Debug prints removed.

## Benchmark of the published measurements

The 172 measurements of the benchmark of version 2.1.1 (27 synthetic vowels and 16 singing excerpts, four estimators) were repeated with this code and the stored options. Status is unchanged: 171 measured, 1 octave error unresolved (REAPER).

Median absolute difference from the target (synthetic) or from the reference (singing), 2.1.1 -> 2.2.0:

| Material | Estimator | Rate (Hz) | Half-extent (cents) |
|---|---|---|---|
| Synthetic | Praat | 0.004 -> 0.002 | 2.15 -> 2.12 |
| Synthetic | pYIN | 0.003 -> 0.003 | 0.92 -> 0.85 |
| Synthetic | HPS | 0.004 -> 0.002 | 1.65 -> 1.65 |
| Synthetic | REAPER | 0.005 -> 0.003 | 3.42 -> 3.48 |
| Singing | Praat | 0.041 -> 0.025 | 22.5 -> 15.0 |
| Singing | pYIN | 0.046 -> 0.029 | 9.1 -> 7.8 |
| Singing | HPS | 0.074 -> 0.037 | 16.4 -> 12.9 |
| Singing | REAPER | 0.027 -> 0.050 | 11.4 -> 16.4 |

On the synthetic vowels the median signed rate error falls from about +0.004 Hz to below +0.001 Hz, and the largest rate error from 0.09 to 0.01 Hz (Praat) and from 0.27 to 0.03 Hz (REAPER).

The singing reference is a measurement by another method (RMS-based extent), not a ground truth. Individual singing excerpts change by up to 0.85 Hz and 30 cents; the largest changes are HPS and REAPER contours of excerpts with 2 to 9 complete cycles.

The change on the singing excerpts was examined by repeating the 64 measurements with the earlier outlier filter, with the earlier treatment of half-cycles next to an interruption, and with both. Neither accounts for the change (median difference from 2.1.1 unchanged in all four estimators), so it comes from the timing and level of the extrema. Each result was then compared with an estimate taken from the same F0 contour by a different method (period from upward zero crossings of the fundamental band, half-extent from the cycle range of a contour that keeps harmonics 1 to 3), over the 54 contours where that estimate is usable:

| Estimator | Half-extent, median absolute difference (cents) | Rate, median absolute difference (Hz) |
|---|---|---|
| Praat | 10.1 -> 3.1 | 0.042 -> 0.036 |
| pYIN | 3.3 -> 2.2 | 0.062 -> 0.099 |
| HPS | 6.6 -> 1.7 | 0.051 -> 0.059 |
| REAPER | 10.1 -> 3.3 | 0.070 -> 0.084 |

The half-extent of 2.1.1 was biased upward on real voices because tracker noise switched the cycle model to raw-contour timing in part of the files (correction A1). For the rate, the two independent estimates of the same contour (zero crossings and autocorrelation) differ from each other by a median of 0.03 to 0.06 Hz, so the rate changes are within what the definition of the rate allows.

The table of this paragraph was obtained with the mean of the per-cycle rates. That mean exceeds the reciprocal of the mean period by about the squared CV when the periods vary (0.45 % at a rate CV of 6.7 %, the median of the singing excerpts). On 69 synthetic voices with a known number of cycles per second, a cycle-to-cycle period jitter of 10 % / 20 % gave an error of +0.040 / +0.134 Hz for the mean of the rates and +0.016 / +0.022 Hz for the reciprocal of the mean period; both are exact within 0.001 Hz for regular vibrato. From 2.2.0 the primary rate is therefore the reciprocal of the mean period of the complete cycles (`primary_rate_definition = "mean_period"`). The mean of the per-cycle rates remains in `FullCycle_Rate_Hz`, and `primary_rate_definition = "full_cycle"` restores it as the primary rate. The benchmark table above uses the new primary rate.

## Known limits after the corrections

- The nonlinear regularity index (`Regularity_Index`) still falls with a slow ramp of extent or drift of rate (extent 10 -> 50 cents in 4 s: 84; rate 5 -> 7 Hz: 82), because its cycle CVs include the trend. Core FM measures variability about the trend.
- Band noise of 4-7 Hz with the extent of a vibrato is scored (low), not rejected.
- Excerpts shorter than about 1.2 s give no Core FM; shorter than about 1.6 s give no cycle-shape values.
- The phase-slip detector gives about 4 false slips per 100 cycles at 20 % cycle-to-cycle period jitter.
- A contour with corners (triangle wave) is measured on its 20 Hz band-limited version: half-extent 46.9 for a true 50.
- The F0 noise floor is a lower bound when the tracker's frame noise is correlated.
- All label thresholds are heuristic; none has a normative source.

## Regression checks

| File | Checks |
|---|---|
| `tests/validation_audit_2_1.py` | 22 |
| `tests/validation_suite.py` | 8 |
| `tests/audit_2_2_cycle_regularity.py` | 22 |
| `tests/audit_2_2_dynamics.py` | 24 |
| `tests/audit_2_2_corefm.py` | 21 |
| `tests/audit_2_2_modulation_shape.py` | 15 |
| `tests/audit_2_2_amfm_profile.py` | 20 |
| `tests/audit_2_2_periodicity.py` | 12 |


## Part 1. Cycle model, cycle measures, nonlinear regularity, filters, F0 noise floor

Files: `cycle_model.py`, `core.py`, `regularity.py`, `filters.py`, `f0_noise_floor.py`.
Regression checks: `tests/audit_2_2_cycle_regularity.py` (16 checks, all pass); `tests/validation_audit_2_1.py` (22) and `tests/validation_suite.py` (8) still pass unchanged.
Test signal unless stated: 5.5 Hz, 50 cents half-extent, F0 frames at 200 Hz, default analysis options.

### A. Cycle model (primary cycle table)

#### A1. One timing definition for the extrema (defects 5, 6, 7, 8)
- **Where:** `cycle_model.py` - `timing_contour`, `locate_extrema`, `shape_adaptive_extrema` (rewritten); `refine_raw_extrema`, `_apply_flat_extremum_rule`, `_raw_half_cycles` removed. `core.detect_vibrato_cycles` unchanged in signature.
- **Wrong:** extremum times came from the 3-9 Hz band-passed contour, or from a five-point quartic fit of the raw contour, chosen by three rules (5 % asymmetry threshold on the median of absolute values, split extremum, flat extremum). (a) The band-pass smoothed cycle-to-cycle timing, more at higher rates. (b) Its start/end transient lasted about 0.7 s, longer than the one-period edge guard. (c) The flat rule mixed both sources inside one region. (d) Noise alone triggered the switch to raw times.
- **Changed:** the band-passed contour only finds and labels the extrema. Each extremum is timed on the raw contour low-passed at 20 Hz (zero phase, same band as the regularity layer): midpoints of the chords at 8 % and 16 % of the local excursion, extrapolated to the apex. The level is the raw contour at the apex of that low-passed contour. No mode switch. Gap rule and peak <= trough rule unchanged; the gap rule now also sees a hole in the time axis.
- **Before -> after:**
  - perfect sinusoid, jitter at 1.5 / 4 / 16 s: 0.82 / 0.25 / 0.06 % -> 0.02 % at every duration; CV of rate 0.69 / 0.36 / 0.17 % -> 0.015 %.
  - true 4.10 % period jitter recovered at 5.5 / 7.0 / 7.5 Hz: 3.29 / 2.37 / 2.05 % (80 / 58 / 50 %) -> 3.84 / 3.76 / 3.72 % (94 / 92 / 91 %).
  - periodic 50[sin x + a sin 2x], duration asymmetry for true -7.45 / -16.72 / -26.48 %: -0.32 / -13.3 / -26.4 % -> -7.45 / -16.9 / -26.8 %; jitter at a = 0.15: 3.1 % -> 0.02 %.
  - sinusoid + 6-cent noise, 60 trials: jitter 4.88 % (SD 2.72; two populations, 1.42 % and 6.88 %) -> 4.03 % (SD 0.52); half-extent 52.81 -> 50.86 cents.
- **Meaning of exported values:** `preserve_shape` / `CycleModel_ShapePreserved_Regions` is now only a description (|median signed asymmetry| > 5 % over >= 8 cycles) and no longer changes the computation. `n_flat_extrema` is always 0. New info keys: `median_amplitude_asymmetry_percent`, `median_duration_asymmetry_percent`, `n_fallback_extrema`, `timing_model`. `CycleModel` text in the GUI ("shape_adaptive (web 0.9.9)") should read "lowpass20_chord_midpoint (2.2.0)".
- **Known limit:** a contour with corners (triangle wave) is measured on its 20 Hz band-limited version: 30 % rise fraction gives -30.4 % (true -40 %; 2.1.1: -34.5 %) and half-extent 46.9 (true 50; 2.1.1: 47.8). Noise-induced jitter is 0.70 % per cent of white frame noise at 50 cents (2.1.1, unswitched: 0.25 %): the price of not smoothing real jitter.

#### A2. Jitter and shimmer between neighbouring cycles only; within-region SD (defect 11)
- **Where:** `cycle_model.py` - `_same_anchor_runs`, `_anchor_terms`, `_same_anchor_perturbation`, `_within_region_sd`, `summarize_full_cycles`.
- **Wrong:** consecutive list entries were differenced even across a rejected half-cycle or a region boundary; SD and CV of pooled regions included the difference between regions.
- **Changed:** differences only where one window starts where the previous one ends, in the same region; SD pooled within regions (`Region_Start`, `Region_End`, `File_Name` keys).
- **Before -> after:** two perfectly regular regions (5 Hz / 50 c and 6 Hz / 60 c) pooled: jitter 1.01 %, shimmer 1.01 %, CV rate 9.21 %, CV extent 9.21 % -> 0, 0, 0, 0. Period glide with 8 cycles removed: 1.50 % -> 1.09 % (the value of the neighbours).
- **Meaning:** `FullCycle_Rate_SD_Hz`, `FullCycle_Rate_CV_percent`, `FullCycle_HalfExtent_SD_cents`, `FullCycle_HalfExtent_CV_percent` are within-region values when several regions are pooled (identical to before for one region).

#### A3. Complete-cycle jitter metrics (defect 9)
- **Where:** new `cycle_model.full_cycle_jitter_metrics(full)`; docstring of `core.compute_jitter_metrics`.
- **Wrong:** the GUI fed `compute_jitter_metrics` with doubled half-cycle durations, which alternate when rise and fall differ.
- **Changed:** same five keys computed on complete-cycle periods, per anchor, neighbours only. `compute_jitter_metrics` formulas were correct and are unchanged.
- **Before -> after:** periodic triangle, 30 % rise: local jitter 69.0 %, RAP 46.0 %, PPQ5 27.6 % -> 0.09 %, 0.04 %, 0.07 %. Needs the caller change listed in the report.

#### A4. Cycle shape integrals (lesser observation)
- **Where:** `cycle_model.cycle_shape_statistics`.
- **Changed:** the cycle contour is densified with a cubic spline before the (exact piecewise-linear) integrals.
- **Before -> after:** mean absolute deviation of a 50-cent sinusoid 31.52 -> 31.81 (exact 31.83); triangle 24.8 -> 24.98 (exact 25).
- **Name:** `Shape_Cycle_MAD_cents` is a mean absolute deviation; the same number is also exported as `Shape_Cycle_MeanAbsDeviation_cents`.

### B. Half-cycle statistics (`core.py`)

#### B1. Sample SD everywhere; "jitter" is a jitter (defects 9, 10)
- **Where:** `core.analyze_vibrato`, new `core.half_cycle_duration_jitter`, `core._sample_sd`.
- **Wrong:** `stdev_*` used ddof = 0 while the CVs used ddof = 1; `jitter` was the population CV of half-cycle durations as a fraction.
- **Changed:** all SDs ddof = 1 (NaN for one value). `jitter` = mean |T[i] - T[i-2]| / mean T (same-direction neighbours, fraction; `jitter_percent` in %). The former quantity is `cv_cycle_time_percent` (%, ddof = 1). Optional `start_times` restricts to contiguous half-cycles.
- **Before -> after:** five half-cycles: SD/mean 6.57 % vs CV 7.35 % -> both 7.35 %. Periodic triangle 30 % rise: `jitter` 0.345 -> 0.0025.
- **Meaning:** `Global_Jitter` changes meaning (and falls for asymmetric vibrato); `CV_HalfCycleDuration_%` must be read from `cv_cycle_time_percent` (caller change).

#### B2. `compute_cv`, `filter_vibrato_cycles`
- `compute_cv` uses the same half-cycles for both CVs when the arrays have equal length. `filter_vibrato_cycles` rejects a half-cycle whose rate is not defined (it was kept).

### C. Nonlinear regularity layer (`regularity.py`)

#### C1. Period-normalised, detrended series (defect 3; sampling-rate independence)
- **Where:** `period_normalised_series`, `analyze_vibrato_regularity`, `sample_entropy_segments`.
- **Wrong:** SampEn and the recurrence analysis ran on the 100 Hz mean-centred contour: values depended on pitch drift, on the contour sampling rate and on the vibrato rate (samples per cycle).
- **Changed:** the low-passed contour is resampled at 16 points per mean vibrato period (cubic spline) and its one-period running mean is subtracted (zero gain at the vibrato rate and harmonics, removes drift). Embedding delay = 1/4 period (4 points).
- **Before -> after:** perfect sinusoid with 0 / 100 / 200 cents linear drift: SampEn 0.118 / 0.501 / 0.630, L 36 / 13.5 / 10.5 samples -> SampEn 0.000, L 4.000 in all three.
- **Values at 50 / 100 / 200 Hz contour sampling:** perfect sinusoid SampEn 0.000 / 0.000 / 0.000; 10 % rate jitter 0.256 / 0.242 / 0.243 (DET 0.984 / 0.983 / 0.983, L 0.616 / 0.622 / 0.620); sinusoid + 10-cent white frame noise 0.872 / 0.639 / 0.586. The last one differs because linear resampling without anti-alias filter lets a different share of the white frame noise through the 20 Hz low-pass (cycle jitter of the same contours: 7.8 / 5.7 / 5.1 %); the contour itself differs, not the measure.
- **Meaning:** `Regularity_SampEn` is now SampEn(m = 3, r = 0.1 SD) of the 16-points-per-period detrended series; a strictly periodic vibrato gives 0. Old and new values are not comparable.

#### C2. Recurrence threshold (defect 1)
- **Where:** `adaptive_recurrence_matrix`, `recurrence_rate_from_matrix`, `_outside_theiler_band`.
- **Wrong:** epsilon searched on a 0.05 grid; no Theiler window.
- **Changed:** epsilon = target quantile of the distances of the pairs outside the Theiler window ((m-1) x delay = half a period) and inside the same segment; never below 0.02 SD. `epsilon_step` is ignored.
- **Before -> after:** perfect sinusoids 4-8 Hz: RR 0.0325-0.0601, DET 0.847-1.000, label "Irregular / complex" at 7.5 Hz -> DET 1.000 and "Highly regular" at every rate; RR = 0.0500 for any signal that is not strictly periodic (0.0626 for a strictly periodic one: its exact repetitions alone are 1/16 of the pairs).

#### C3. Line length (defect 2; cap now 3 periods, see F)
- **Where:** `compute_rqa_metrics`, `_diagonal_lines`.
- **Wrong:** mean diagonal length in samples, including lines cut by the matrix border: 92 / 192 / 392 for 2 / 4 / 8 s of the same sinusoid.
- **Changed:** restricted mean line length E[min(length, 4 periods)], in vibrato periods; lines cut by a border or a segment boundary are used only if they reach the cap.
- **Before -> after:** perfect sinusoid, 2 / 4 / 8 s and 4-8 Hz: 10.6-392 samples -> 4.000 periods. 5 % rate jitter, 25 vs 75 cycles: ratio within 0.75-1.30 (test).
- **Meaning:** `Regularity_L` (also `Regularity_L_periods`) is in vibrato periods, maximum 4. NaN for notes too short to hold a 4-period line.

#### C4. Gaps and regions (defect 4)
- **Where:** `split_contour_segments`, `detect_local_vibrato_cycles` (`cycle_adjacent_to_previous`), `compute_vibrato_jitter_local` / `_shimmer_local` (optional `adjacent`).
- **Wrong:** unvoiced gaps were bridged by a straight line; cycles on both sides of a rejected cycle were differenced.
- **Changed:** the contour is split at holes longer than max(30 ms, 2.5 frames); cycles, SampEn templates and recurrences stay inside segments; jitter and shimmer use neighbouring cycles only.
- **Before -> after:** perfect sinusoid with a 0.2 s gap: jitter 6.69 %, CV rate 9.29 %, rate 5.408 Hz -> 0.01 %, 0.02 %, 5.500 Hz. Two regions with original time stamps: CV rate 15.6 % -> 0.01 %. The GUI must pass un-spliced time stamps (caller change).

#### C5. Index and label (lesser observations)
- **Where:** `compute_preliminary_regularity_index`, `classify_regularity`, `LABEL_THRESHOLDS`.
- **Changed:** index is NaN when an input is missing or fewer than 5 cycles exist (was 75 for a glide without vibrato, 80 without SampEn); L term saturates at 1 period; a strictly periodic vibrato reaches 100 (was 97.8-100). The label also needs the cycle measures to meet thresholds (jitter, CV rate, shimmer, CV half-extent).
- **Before -> after:** 10 % rate jitter: "Highly regular" 10/10 -> "Mixed or transition-rich" 8/10, "Irregular / complex" 2/10. Index for rate jitter 0 / 1 / 2 / 5 / 10 / 20 %: 98.8 / 98.0 / 97.3 / 95.0 / 87.0 / 74.0 -> 100.0 / 98.1 / 97.2 / 90.2 / 81.9 / 71.1.
- **Meaning:** `Regularity_Index` values of all files change (new SampEn / DET / L). Thresholds and weights remain heuristic, set on synthetic contours, not validated on voices.

#### C6. Figure
- Title and file name on separate lines above the panels; legends in free bands; recurrence plot in the dark theme with axes in vibrato periods and RR / epsilon in the title; cycle axes with minimum spans (+/- 0.25 Hz or 5 %, +/- 2 cents or 10 %); integer cycle ticks; "half-extent" wording; embedding note shows the real parameters. Before / after PNGs in `audit/agent1/fix/`.

### D. `f0_noise_floor.py`
- Regions pooled as RMS: SDs 1 and 5 cents -> 2.88 before, 3.41 after (true 3.61; one realisation).
- High-pass cutoff 35 Hz for frame rates of 90-125 Hz (was 25 Hz): noise-free contour with a 5 % fifth harmonic at 100 Hz frame rate 1.85 -> 0.07 cents; 7 Hz triangle 1.45 -> 1.17 cents. White noise still exact (SD 2 -> 2.0).
- Not fixed: the estimate assumes white frame noise; correlated frame noise is underestimated 2 to 3.5 times. Stated in the module docstring as a lower bound.

### E. `filters.py`
- `filter_pitch_outliers(..., times=None, max_outlier_run_s=0.25)`: with frame times, a run outside the global window lasting more than 0.25 s is kept unless its median is a harmonic multiple of the global median. Second note 400 cents higher: 31.1 % of the frames removed -> 0 %; 1 s octave error still removed. Without `times` the behaviour is unchanged (caller change).
- Debug prints replaced by `logging` (level DEBUG).

### Not changed
- Shape codebook K1 error grows with frame noise (1.5 % per cent of noise at 50 cents): correcting it needs a noise estimate that the function does not receive.
- Half-extent of contours with corners (see A1).

### F. Second round (end-to-end grid of 69 synthetic voices, WAV -> Praat -> analysis)

Constants changed since the sections above: line cap 3 vibrato periods (was 4), recurrence-threshold floor 0.30 SD (was 0.02), SampEn template values a quarter period apart (were consecutive points). Where sections C1-C3 quote "4.000 periods" read "3.000".

#### F1. No cliff in the nonlinear measures
- **Where:** `regularity.adaptive_recurrence_matrix` (`epsilon_floor`), `_diagonal_lines` / `compute_rqa_metrics` (`bridge`), `sample_entropy_segments` (`delay`), `analyze_vibrato_regularity` (period estimate, vibrato runs, effective line cap).
- **Wrong:** (a) the vibrato period was the mean of the cycle periods; one displaced first peak (0.1 % error) shifted the period-normalised series by 0.3 points over 20 cycles, more than the 0.02 SD threshold floor, and L fell from the cap to 0.7. (b) The quantile threshold followed deviations of a fraction of a cent. (c) SampEn with consecutive points gave a positive value to a periodic cycle that contains two similar stretches. (d) A straight stretch before the vibrato was part of the series.
- **Changed:** period = least-squares slope of peak time against cycle number over all runs of neighbouring cycles; threshold floor 0.30 SD of the series; a diagonal line may pass over one non-recurrent point; SampEn templates span half a period (delay = embedding delay); the series is built only from runs of neighbouring cycles (first to last peak); when the longest run cannot hold a line of the cap length, the cap is the longest line it can hold (exported as `Regularity_LineCap_periods`).
- **Before -> after (end-to-end grid, Index):** f0_660 93.5 -> 99.9; h2_20 92.2 -> 100.0; noise02_s0 86.5 -> 97.3; noise05_s0 77.8 -> 80.4; noise10_s0 57.6 -> 58.1; noise20_s0 33.8 -> 35.6; onset1s 82.9 -> 100.0 (onset2s 99.2 -> 99.9); frag1 97.0 -> 99.9; frag2 93.0 -> 100.0.
- **Index on contours of known irregularity** (frames at 200 Hz, mean of 5 seeds; full table in `audit/agent1/r2/index_table.out`): perfect sinusoid 100.0; periodic with 10 / 20 / 40 % second harmonic 100.0 / 100.0 / 100.0; white frame noise 0.2 / 1 / 2 / 5 / 10 / 20 cents 99.9 / 99.5 / 98.6 / 92.6 / 65.8 / 46.3; rate jitter 2 / 5 / 10 / 20 % 96.4 / 87.3 / 78.3 / 68.2; extent variability 5 / 10 / 20 / 40 % 98.8 / 96.6 / 92.1 / 79.3; vibrato after 1 s / 2 s of straight tone 100.0 / 100.0; 5 % rate jitter at 4.5 / 5.5 / 6.5 / 7.5 Hz 85.9 / 87.3 / 88.0 / 88.3; at 1.5 / 3 / 6 s 84.0 / 88.5 / 88.4.
- **Meaning:** `Regularity_SampEn` scale changes again (delayed templates: 5 % rate jitter gives about 0.45). `Regularity_RR` exceeds 0.05 when the floor applies (0.0625 for a periodic contour). `Regularity_L` maximum is 3, or less for runs shorter than about 5 cycles.

#### F2. Regularity layer uses the extremum identification of the primary model
- **Where:** `regularity.detect_local_vibrato_cycles` (rewritten), `dominant_vibrato_rate` (new).
- **Wrong:** peaks of the 20 Hz low-passed contour were taken directly; a crest with two nearly equal maxima was split or paired with the wrong maximum.
- **Changed:** band-pass at 0.55-1.65 times the dominant rate to find one peak and one trough per period, `core.detect_vibrato_cycles` / `cycle_model.locate_extrema` for time and level, `core.filter_vibrato_cycles` and `core.exclude_edge_half_cycles` as in the primary analysis. Pass the unfiltered contour.
- **Before -> after:** h2_40 `Regularity_Jitter_Local_%` 25.8 -> 0.06 (primary 0.06); label "Irregular / complex" -> "Highly regular". On 5 % rate jitter the layer and the primary peak-anchored cycles agree within 10 %.
- **Meaning:** `Regularity_NumCycles` is lower by about two (one period guarded at each end, as in the primary table). Cycle half-extents are read on the unfiltered contour.

#### F3. Cycles on the fade into or out of a vibrato interruption
- **Where:** `core.exclude_edge_half_cycles` (new `vibrato_gap_periods=1.0`).
- **Wrong:** the edge guard knew only voiced-segment boundaries. Where the vibrato stopped and restarted inside a voiced segment, the half-cycles on the 80 ms fades (durations 69-87 ms instead of 91) were measured.
- **Changed:** half-cycles form runs (a run ends where at least one complete cycle is missing); half-cycles within one period of a run boundary inside a voiced segment are excluded.
- **Before -> after (end to end):** frag1 rate 5.554 -> 5.500 Hz, CV 3.70 -> 0.07 %, jitter 1.07 -> 0.11 %, half-extent 49.15 -> 49.79; frag2 rate 5.698 -> 5.500 Hz, CV 7.11 -> 0.07 %, jitter 4.06 -> 0.11 %, half-extent 46.94 -> 49.79; onset1s 5.522 -> 5.500 Hz, CV 1.32 -> 0.07 %; onset2s 5.536 -> 5.500 Hz, CV 1.63 -> 0.07 %. The other 64 files of the grid are unchanged to the printed precision.

#### F4. Outlier filter cut the extreme of every cycle of an asymmetric vibrato
- **Where:** `filters.filter_pitch_outliers`.
- **Wrong:** median +/- 5 MAD is not symmetric about a cycle whose troughs are deep and narrow; the trough frames of every cycle of h2_40 were deleted and the half-extent was measured on the interpolated stumps.
- **Changed:** a run of frames outside the window is kept when it joins the frames on both sides without a jump (step above 1.5 times the 99th percentile of the in-window frame steps, at least 10 cents).
- **Before -> after:** h2_40 half-extent 45.03 -> 52.46 cents (true 52.81); extent shimmer of the regularity layer 3.4 -> 0.14 %.
- **Rule in full:** frames outside median +/- 5 MAD are removed unless they can be reached from a frame inside the window, on either side, through frame-to-frame steps no larger than 1.5 times the 99th percentile of the in-window steps (at least 10 cents). Octave errors and spikes are separated from the contour by a jump on both sides and are still removed (tested: single frames and runs of 3 to 10 frames at x2 and x0.5).
- **Frames removed (Praat track), 2.1.1 -> 2.2.0:** h2_40 103 of 797 (22 gaps) -> 0; h2_20, base_s0, ext150, noise20_s0 0 -> 0. The 16 singing files: 13 unchanged (10 with 0 frames; BS10_Ab3 10 -> 10; AT06_E4 5 -> 5; and 1 below), SP12_D5 1 -> 0, BSP14_Eb4 3 -> 2, MS04_B3 2 -> 0.
- **Primary values end to end:** h2_40 half-extent 45.05 -> 52.46, upper extent 34.07 -> 35.57 (true 35.6), lower extent 56.04 -> 69.36 (true 70), rate 5.500 -> 5.500, CV of rate 0.31 -> 0.04 %; h2_20, base_s0, ext150 and noise20_s0 identical before and after.


## Part 2. Dynamic vibrato analysis

Regression tests: `tests/audit_2_2_dynamics.py` (24 checks). Test signals are synthetic F0 contours of known rate,
half-extent, drift and timing, at 220 Hz, 100 frames/s unless stated. "Before" is VibratoScope 2.1.1.

**Switch.** All corrections are active by default (`dynamics_2_2_corrections = True`).
`DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS` now also sets `dynamics_2_2_corrections = False`, which runs the unchanged
2.1.1 code (`_extract_vibrato_dynamics_legacy`, `_analyze_vibrato_dynamics_legacy`); on seven test contours its
outputs are identical to 2.1.1 to 1e-9 (`audit/agent3/fix/legacy_baseline.py`). The Core FM layer, which the GUI
computes from a run with those options, therefore does not change until that layer is adapted.

**Unchanged steady-state values** (pure 5.5 Hz, 50-cent sinusoid, 4 s): rate 5.5003 -> 5.5000 Hz; half-extent
50.006 -> 50.003 cents; half-extent between 2.5 and 12 Hz 49.97-50.09 -> 50.00-50.01; rate slope of a 5 -> 6.5 Hz drift
0.3768 -> 0.3749 Hz/s (true 0.375); extent slope of 20 -> 80 cents 15.01 -> 15.00 c/s; emergence of a gradual onset
1.11 -> 1.10 s (true 1.10); onset stabilization 0.27 -> 0.28 s (true 0.275).

---

#### C1. Segment extension before filtering and before the Hilbert transform (D1)
- **Function:** `_extract_core_tracks_2_2`, `_extend_for_filtering`, `_ar_continuation`, `_burg_ar_coefficients`.
- **Wrong:** `scipy.signal.hilbert` is FFT-based and treats the excerpt as periodic, so the vibrato of one end of the ROI
  appeared at the other end; the zero-phase filters also had no data beyond the ROI.
- **Changed:** every voiced segment of log-F0 is continued for 1 s at each end by linear prediction (Burg AR, order 24,
  fitted on the nearest 1.5 s; straight line plus AR remainder), then reference filter, band-pass and Hilbert transform
  are applied, and the result is cropped. Mirror reflection is the fallback for segments too short for a model.
  The dynamic tracks are then set to NaN for `edge_trim_cycles` = 0.5 period at each segment end.
- **Numbers:** flat tone 1 s then 50-cent vibrato to the ROI end: half-extent at t = 0: 14.2-22.2 cents (gain correction off)
  -> at most 2.1 cents over 0-0.8 s. Vibrato then flat last second: 68.3 cents at the end -> below 3 cents.
  Maximum error in the first and last 0.36 s (rate drift / extent growth / both): half-extent 12.5 / 165 / 34.7 cents
  -> 0.31 / 0.15 / 0.36; rate 1.59 / 4.31 / 3.00 Hz -> 0.015 / 0.019 / 0.053.
- **Export:** `Dynamic_Extent_Cents`, `Dynamic_Rate_Hz`, `Dynamic_RFC_*` are NaN in the first and last 0.09 s (at 5.5 Hz)
  of each voiced segment. New key `Dynamics_EdgeTrim_s`.

#### C2. Filter-gain compensation at the core vibrato rate (D2)
- **Function:** `_extract_core_tracks_2_2`, `_core_rate_from_raw`.
- **Wrong:** the gain was evaluated at the local instantaneous rate, which is not a vibrato rate on a straight tone,
  in noise or at edges; the half-extent was multiplied by up to 6.67 there.
- **Changed:** one gain for the excerpt, at the core rate (median instantaneous rate where the envelope is at least half
  of its 90th percentile and the rate is inside the band).
- **Numbers:** straight tone 1 s then abrupt vibrato, noise 0-2 cents: pre-vibrato half-extent mean 14-16, max 49-54 cents
  -> mean 0.9-1.4, max 2.1-2.8 cents; onset detected in 0 of 11 -> 11 of 11 runs (also 5 of 5 at 5 cents of noise),
  emergence 0.92-0.93 s for a true abrupt start at 1.00 s; excerpt `cropped_steady_excerpt` -> `onset_to_steady_excerpt`.
- **Export:** new keys `Dynamics_CoreRate_Hz`, `Dynamics_CoreHalfExtent_cents`.

#### C3. No vibrato: absolute floor, rate masked, NaN summary (D13)
- **Function:** `_extract_core_tracks_2_2`, `analyze_vibrato_dynamics`, `_compute_stability_index`.
- **Wrong:** the envelope was normalised to its own 75th percentile, so a straight tone with tracker noise was analysed
  as vibrato; without a stable region `StabilityIndex` was 100 - fragmentation (50 or 100).
- **Changed:** new option `min_vibrato_half_extent_cents` = 10 (the `min_half_extent` of the cycle analysis). When the
  core half-extent is below it: `Dynamics_VibratoDetected = False`, `ExcerptKind` and `Label` = `no_vibrato_detected`,
  every summary measure NaN, rate track NaN. Otherwise a sample has vibrato when its half-extent reaches the presence
  threshold (`emergence_ratio` x core half-extent, exported as `Dynamics_PresenceThreshold_cents`); `Dynamic_Rate_Hz`
  is NaN below it. `StabilityIndex` is NaN when both CVs are missing.
- **Numbers:** straight tone + 3-cent noise: StabilityIndex 50.0 / 51.7 / 27.1, label `partially_stable_vibrato`,
  "stable" 1.6-2.5 cents at 7-9 Hz -> all NaN, `no_vibrato_detected` (4 of 4 seeds). A 15-cent vibrato: 15.0 cents.
- **Meaning:** `Dynamics_StabilityIndex`, `Dynamics_FragmentationIndex` and the continuity indices can now be NaN.

#### C4. Release start, release end, destabilization time; crescendo; phase labels (D3, D4, D5)
- **Function:** `_detect_release`, `_build_phase_sequence`, `_validate_release_candidate` (`require_extent_drop`).
- **Wrong:** "not stable" counted as release, so the release always began one sample after the steady run
  (`ReleaseDestabilizationTime_s` = 0.010 s in 10 of 10 shapes), `ReleaseEnd_s` was the ROI end, a crescendo was a
  release, a clean decay was `fragmented` and the straight tone after it `release`.
- **Changed:** a release is a fall of the half-extent after the last stable sample to 35 % of the core half-extent
  (`release_energy_ratio`) for at least 0.08 s. It starts at the last downward crossing of the lower edge of the stable
  band, and ends (extinction) where the half-extent stays below the presence threshold.
  `ReleaseDestabilizationTime_s` = extinction time - end of the last steady run (the mirror of
  `OnsetStabilizationTime_s`). `ReleaseEnd_s` and `ReleaseDestabilizationTime_s` are NaN when the release is not
  completed inside the ROI (boundary note added); all three are NaN without a release.
  Phase names: `pre_vibrato`, `onset_build`, `steady`, `release`, `post_vibrato`, `partial_active`, `fragmented`
  (only between two steady runs), and the new `interrupted`, `no_vibrato`, `not_analyzed`.
- **Numbers:** linear decays of 0.2 / 0.5 / 1.0 / 0.3 / 1.5 s: `ReleaseEnd_s` 5.00 (ROI end) -> 2.68 / 2.91 / 3.31 / 3.25 / 4.21 s
  (true 2.66 / 2.90 / 3.30 / 3.24 / 4.20); `ReleaseDestabilizationTime_s` 0.010 -> 0.14 / 0.29 / 0.56 / 0.18 / 0.84 s
  (true 0.11 / 0.275 / 0.55 / 0.165 / 0.825). Crescendo 20 -> 80 cents: `OffsetPresent` True -> False.
  Clean full episode: phases `pre_vibrato, onset_build, steady, fragmented, release(to ROI end)` ->
  `pre_vibrato, onset_build, steady, release (3.13-3.39 s), post_vibrato`.
- **Meaning:** `Dynamics_ReleaseDestabilizationTime_s` and `Dynamics_ReleaseEnd_s` have new definitions.

#### C5. Fragmentation index measures interruptions (D6)
- **Function:** `_compute_fragmentation_index`, `_vibrato_present_runs`.
- **Wrong:** 25 x (stable runs - 1) + 10 x (phases - 3) + 50 x (share of samples not stable): mostly the share of the ROI
  that is not steady vibrato.
- **Changed:** the vibrato is cut into continuous runs by its interruptions (no vibrato, or unvoiced, for more than
  `merge_short_gaps_s` = 0.08 s). Index = 100 x (1 - sum L_i^2 / (sum L_i)^2) = 100 x (1 - 1/N_eff): 0 for one
  uninterrupted vibrato, 50 for two equal pieces, 67 for three. NaN without vibrato.
- **Numbers:** the same clean 3 s vibrato with 0 / 1 / 1+1 / 2+2 s of straight tone around it: 2.3 / 25.6 / 44.7 / 51.9
  -> 0.0 in all four (StabilityIndex 98.0-83.2 -> 99.9-95.8). Two interruptions of 0.4 s in 6 s: 66.7.
  10 % period jitter: 0.0.
- **Export:** new keys `Dynamics_StraightToneShare`, `Dynamics_VibratoPresentShare` (shares of the analysed samples,
  0-1) and `Dynamics_InterruptionCount`. `Dynamics_FragmentationIndex` keeps its name and 0-100 range with the new meaning.

#### C6. Unvoiced gaps are not bridged (D14)
- **Function:** `_resample_to_uniform_time` (`max_gap_s`), `_extract_core_tracks_2_2`.
- **Wrong:** invalid frames were removed before interpolation, so a gap became a straight pitch line.
- **Changed:** grid samples inside a gap longer than max(`max_bridged_gap_s` = 0.08 s, 2.5 frame hops) stay NaN; each
  voiced segment is analysed on its own (C1); segments shorter than `min_segment_s` = 0.35 s are not analysed.
  The limit equals `merge_short_gaps_s`, the shortest break that counts as an interruption; shorter tracker
  dropouts are interpolated (see C18).
- **Numbers:** 0.6 s removed from a steady vibrato: NaN samples 0 -> 61; `OffsetPresent` True -> False; phases
  `fragmented / release / fragmented / release` -> `steady / not_analyzed / steady`; `InterruptionCount` 1;
  Fragmentation 65.0 -> 49.8; rate 5.471 -> 5.500 Hz; CV extent 2.14 -> 0.05 %.

#### C7. Drift rate from the de-vibratoed midline (D7)
- **Function:** `_compute_drift_rate`.
- **Wrong:** one straight line through the whole slow reference line, whose ends bend with the vibrato phase.
- **Changed:** slope of the pitch in cents averaged twice over one vibrato period, using only samples whose averaging
  windows lie inside a voiced segment; NaN when less than two periods remain.
- **Numbers:** zero true drift, range over eight start phases: +/-31.4 / +/-7.0 / +/-1.75 c/s at 1 / 2 / 4 s ->
  +/-0.02 / +/-0.01 / 0.00. True 10 c/s over 1 s: 8.42 -> 10.00. ROI of 0.5 s: -64 and -102 c/s -> NaN.

#### C8. Dynamic range and short ROIs (D8, D9)
- **Function:** `analyze_vibrato_dynamics`.
- **Wrong:** P95 - P5 over the whole track, edge transients included; on short ROIs the edge guard of the stable
  statistics was dropped silently.
- **Changed:** ranges over the samples where vibrato is present (edges already trimmed, C1); stable statistics over the
  trimmed track. An ROI shorter than `min_segment_s` gives NaN.
- **Numbers:** perfect sinusoid, `DynamicRangeExtent_cents` 33.9 / 15.4 / 8.7 at 1 / 2 / 4 s -> 0.16 / 0.15 / 0.09;
  `DynamicRangeRate_Hz` 2.37 / 2.0 / 0.60 -> 0.01. ROI of 0.5 s: CV rate 8.6-9.4 % -> 0.07-0.26 %, CV extent
  10.6-13.1 % -> 0.10-0.39 %, StabilityIndex 64-68 -> 99.

#### C9. `Dynamics_StableCVRFC_%` (D10)
- **Function:** `_per_half_cycle_peak_rfc_cv`.
- **Wrong:** CV of all |RFC| samples: 48.3 % for any sinusoid.
- **Changed:** CV of the peak |RFC| of each half-cycle (parabolic interpolation), rising and falling half-cycles each
  divided by their own mean. Same key.
- **Numbers:** sinusoid 48.48 % -> 0.03 %; periodic asymmetric triangle 0.3-1.1 %; half-extent modulated by +/-20 %:
  14.2 % (theory 14.1 %).
- **Meaning:** same name, new definition.

#### C10. First movement: initial phase and polarity (D11)
- **Function:** `_compute_initial_phase_and_polarity`.
- **Wrong:** phase and slope were read at the instant the envelope reached 20 % of the core, or at sample 0.
- **Changed:** first extremum of the lightly smoothed pitch (referred to its median before the vibrato) that reaches
  max(3 cents, `first_movement_min_fraction` = 10 % of the core half-extent); polarity = sign of that extremum; phase =
  analytic phase at the preceding zero crossing (0 degrees = upper peak, -90 = upward crossing). `not_available` when
  no onset is validated (the first movement is outside the ROI).
- **Numbers:** 18 onsets with ramps of 0.15-0.35 s: polarity correct 2 of 18 -> 18 of 18, phase within 10 degrees of the true
  -90 / +90. Abrupt start with 2-cent noise: 5 of 5. For fade-ins of 0.5-0.7 s the first excursion is below the
  threshold and the next one is read (8 of the 30 audit cases).

#### C11. Phase-slip detector (D12; revised in the second round)
- **Function:** `analyze_vibrato_dynamics` (inputs of `_compute_phase_continuity_metrics`).
- **Wrong:** one-period mean rate against 0.40 x rate: slips below 0.4 cycle were not seen.
- **Changed:** phase excess, in cycles, over a window of `phase_slip_window_cycles` = 0.5 period against a five-period
  running median. A slip is flagged when the excess reaches `phase_slip_min_cycles` = 0.15 cycle (54 degrees) **and**
  `phase_slip_ripple_factor` = 1.5 times the 90th percentile of the absolute excess of the excerpt (so it stands out
  from the excerpt's own waveform ripple and period jitter), the short-window deviation is at least
  `phase_slip_localisation_ratio` = 1.5 times the one-period deviation at the same instant, and the half-extent is
  at least half the core half-extent. Deviations that are not slips no longer lower the continuity index, which is
  now 100 x (1 - 0.7 x clip(slip fraction / 0.20)).
- **Numbers:** one slip of 90 / 120 / 180 / 270 degrees in 4 s: count 0 / 0 / 1 / 0 -> 1 / 1 / 1 / 1. Quarter-cycle slips
  at random instants with 2-cent noise: 30 of 30; 30 of 30 with 5 % period jitter; 27 of 30 with 10 %.
  False slips under cycle-to-cycle period jitter: 0 per 100 cycles at 5 %, 0.2-0.3 at 10 %, 4.3-4.7 at 20 %
  (first 2.2.0 version: 0 / 0.2 / 6.3). Periodic waveform with 20 / 40 / 60 % second harmonic: 0 slips, continuity 100.
- **Meaning:** `Dynamics_PhaseSlipCount`, `PhaseSlipFraction`, `PhaseSlipRate_per_s` and the continuity index keep
  their names. The continuity index no longer falls with jitter or waveform shape; in an excerpt with heavy jitter
  or a strongly non-sinusoidal waveform only slips larger than 1.5 times that ripple are detected.

#### C12. Envelope half-extent and half peak-to-peak extent (D15)
- **Function:** `_half_peak_to_peak_extent`, `dynamics_result_to_dict`.
- **Wrong:** `Dynamics_StableMeanExtent_cents` is the amplitude of the 2-15 Hz component; nothing said so.
- **Changed:** the value is kept and repeated as `Dynamics_StableEnvelopeHalfExtent_cents`; new
  `Dynamics_StableHalfPeakToPeakExtent_cents` = mean over the cycles of the stable region of |peak - trough| / 2 read on
  the drift-removed contour after 41 ms smoothing (`half_p2p_smoothing_ms`).
- **Numbers:** sinusoid 50.00 / 49.99. Triangle of 50 cents half peak-to-peak, rise fraction 0.50 / 0.35 / 0.25:
  envelope 40.5 / 40.1 / 39.3, half peak-to-peak 45.3 / 45.4 / 45.7 (the smoothing rounds the corners; 47.8 unsmoothed).
  The half peak-to-peak value rises with tracker noise (+0.2 cents at 2 cents of noise, +1.0 at 5).

#### C13. Frame-hop compensation (D16)
- **Function:** `_linear_interpolation_gain`, `_dynamic_extent_preprocessing_gain` (`input_hop_s`).
- **Wrong:** linear interpolation from the frame hop to the 100 Hz grid attenuates the modulation.
- **Changed:** the gain sum over m of sinc^2(f x hop + m), for the spectral images that fold onto the grid, is included in
  the compensation (`compensate_input_hop`). New key `Dynamics_InputHop_s`.
- **Numbers:** 50 cents at hops of 20 / 23.2 ms: 48.57 / 47.41 -> 50.00 / 50.00.

#### C14. Feedback uses time from the ROI start (D17)
- **Function:** `analyze_vibrato_dynamics` -> `_generate_teacher_feedback`.
- **Numbers:** same excerpt with times starting at 0 and at 10 s: "short preparation period" vs "relatively late" ->
  identical text. Event times stay on the input time base.

#### C15. RFC (lesser observations)
- **Function:** `_extract_core_tracks_2_2`, `_mean_rise_fall_rfc`.
- **Changed:** the gain sin(w)/w of the central difference is compensated at the core rate; rising and falling mean
  RFC are divided by the rising and falling time between interpolated zero crossings.
- **Numbers:** mean |RFC| of a sinusoid at 5.5 / 10 / 12 Hz: -1.8 / -4.9 / -9.2 % -> +0.1 / +1.7 / +0.2 %; peak within 0.2 %.
  `StableRFCSymmetry_%` of a sinusoid at 8 Hz (period 12.5 samples): 92.4 -> 99 %.

#### C16. Period average centred (lesser observation)
- The one-period moving average uses an odd number of samples (was 5 ms late with 18 samples).

#### C17. Figure (`plot_vibrato_dynamics_panel`, G1-G11)
- Background no longer drawn with `imshow`: the pitch axis was 0-238 Hz for data at 214-226 Hz (5 % of the height) ->
  about 211-231 Hz; the time axis no longer starts at 0 for data at 12-16 s.
- One-line title; shading key and "half-extent" stated under it.
- Panel C: half-extent and rate on two stacked axes with their own scales, no fill from 0; rate drawn only where
  vibrato is present.
- Labels: "Fundamental frequency (Hz)", "Pitch re slow reference line (cents)", "Half-extent (cents)", "Rate (Hz)",
  "Standard deviations (z)"; panel D series renamed "Relative half-extent (/ 75th percentile, clipped at 1)" and
  "Closeness of extent and rate to the stable core".
- Phase timeline: colour key instead of text in narrow bands; names inside bands only where they fit.
- FM/AM panel: legend and r / lag / PLV box inside the axes; the saved image is always 5550 x 3420 px
  (was 3270 or 3505 px high).
- Event labels at different heights with dark boxes; shading alpha 0.07-0.10 -> 0.16-0.20; table 7.8 -> 9.2 pt, with
  "(0-100)" and "stable" in the row names and the straight-tone share added.
- Before / after images: `audit/agent3/fix/before_fig*.png`, `after_fig*_small.png`.

#### C18. Periodic non-sinusoidal vibrato and tracker dropouts (second round)
- **Function:** `_resample_to_uniform_time` default limit, `_core_rate_from_raw`, slip detector (C11).
- **Wrong (first 2.2.0 version):** grid case `h2_40` (5.5 Hz, modulator sin(phi) + 0.4 sin(2 phi + pi/2), perfectly
  periodic). Praat drops 35-40 ms of frames on nine steep flanks; with the 0.03 s limit these were kept as gaps, the
  voiced pieces between them were shorter than `min_segment_s` and were not analysed, and the result was
  two "interruptions". The vibrato-band extent never fell below the presence threshold (present share 1.0).
  Separately, the core rate was the median instantaneous rate of the strong samples, which is biased for a
  non-sinusoidal waveform (rate and envelope are high together), and the half-period rate ripple of the waveform
  lowered the slip-continuity index.
- **Changed:** gaps up to 0.08 s are interpolated (C6); the core rate is the median of the one-period-averaged rate
  over the part where the 0.36 s-averaged envelope is strong; slip detection as in C11.
- **Numbers (WAV -> Praat -> GUI, `audit/me/run_grid.py`), first 2.2.0 version -> now:**

| case | Fragmentation | Interruptions | Stability | Slips | Slip continuity | Phase-dynamic cont. | Label |
|---|---|---|---|---|---|---|---|
| h2_10 | 0.0 -> 0.0 | 0 -> 0 | 99.1 -> 99.1 | 0 -> 0 | 96.1 -> 100.0 | 97.8 -> 99.7 | stable -> stable |
| h2_20 | 0.0 -> 0.0 | 0 -> 0 | 98.5 -> 98.5 | 0 -> 0 | 92.0 -> 100.0 | 95.5 -> 99.6 | stable -> stable |
| h2_40 | 62.3 -> 0.0 | 2 -> 0 | 79.7 -> 96.8 | 0 -> 0 | 83.1 -> 100.0 | 73.0 -> 99.0 | fragmented -> stable |
| base_s0 | 0.0 -> 0.0 | 0 -> 0 | 99.6 -> 99.6 | 0 -> 0 | 99.9 -> 100.0 | 99.8 -> 99.9 | stable -> stable |
| frag1 | 49.3 -> 49.3 | 1 -> 1 | 83.7 -> 83.7 | 2 -> 0 | 97.8 -> 100.0 | 84.1 -> 85.2 | partially stable (same) |
| frag2 | 66.5 -> 66.5 | 2 -> 2 | 76.4 -> 76.4 | 7 -> 0 | 83.7 -> 100.0 | 71.5 -> 79.6 | fragmented (same) |
| ratejit20_s0 | 0.0 -> 0.0 | 0 -> 0 | 82.2 -> 82.2 | 1 -> 1 | 93.6 -> 96.3 | 91.5 -> 92.8 | stable -> stable |

  `h2_40`: rate 5.50 Hz, envelope half-extent 48.3 -> 48.0 cents, CV rate 1.23 -> 0.81 %, CV extent 2.24 -> 1.61 %.
  `frag1` / `frag2`: the slips reported before were at the fades around the interruptions (the phase underneath is
  continuous in these signals).
- **Regression test:** `test_periodic_second_harmonic_is_not_interrupted` (second harmonic 10-60 %, with the Praat
  dropout pattern at 40 % and 60 %; a 0.12 s gap is still an interruption).

#### C19. AM component treated like the FM tracks (third round)
- **Function:** `extract_vibrato_dynamics`, `_amplitude_component_2_2`, `_amfm_phase_metrics_2_2`, `_vibrato_present_mask`.
- **Wrong:** the RMS level falls at both ends of an excerpt (truncated RMS window, fade of the recording); the slow
  level was removed with a rolling median and the band-pass ran without extension, so the AM component had transients
  of several standard deviations at both ends, and they entered r, lag and PLV. The statistics also included samples
  without vibrato, and the AM phase came from an unpadded Hilbert transform.
- **Changed:** for each voiced segment the level series, without the trimmed edge samples (C1), is extended by linear
  prediction, de-trended with the same low-pass reference as the pitch, band-passed and smoothed, then cropped;
  `Amplitude_Component_dB` is NaN in the trimmed edges and gaps. r, lag, phase lag and PLV use only samples where
  vibrato is present; the AM phase is computed on the extended component. Without vibrato all four are NaN /
  `not_available`.
- **Numbers (WAV -> Praat -> GUI), second-round module -> now:**

| case | r | AM lag after FM (s) | phase lag (deg) | PLV |
|---|---|---|---|---|
| am20_inphase | 0.893 -> 0.998 | -0.0002 -> -0.0014 | -1.8 -> -2.7 | 0.975 -> 0.9995 |
| am20_lag90 | 0.205 -> 0.278 | 0.0388 -> 0.0373 | 73.9 -> 73.8 | 0.966 -> 0.999 |
| am20_anti | -0.719 -> -0.996 | 0.0879 -> 0.0892 | 175.3 -> 176.1 | 0.941 -> 0.999 |
| base_s0 | 0.356 -> 0.992 | 0.0063 -> -0.0004 | 2.9 -> -0.8 | 0.812 -> 0.996 |
| onset1s | 0.226 -> 0.991 | 0.0064 -> -0.0004 | 0.3 -> -1.0 | 0.825 -> 0.995 |

  Largest |z| of the AM component: 5.7 / 3.1 / 5.4 (base_s0 / am20_inphase / onset1s) -> 1.6 / 1.5 / 1.9. `am20_inphase` now agrees with the source-filter module
  (r = 0.991, lag -1.5 ms).
  `base_s0` and `onset1s` have no imposed AM: their RMS level still follows the F0 through the fixed formants of the
  synthetic vowel (AM component SD 0.22-0.27 dB against 1.40 dB with 20 % imposed AM), exactly in phase, which the
  edge transients used to hide; r is scale-free and does not say how deep the AM is. For the same reason
  `am20_lag90` reads 74 degrees, not 90: the imposed quadrature AM adds to that in-phase component (r = cos 74 deg = 0.28).
- **Regression test:** `test_am_component_edges_and_coupling_statistics` (sine carrier without formants, 30 ms fades:
  in phase r >= 0.99, lag within 3 ms; 90 degrees: r within 0.06 of 0, lag 45.5 ms within 4 ms, phase 87-93 degrees;
  antiphase r <= -0.99; straight first second r >= 0.99; no vibrato -> NaN).

---

### Not changed
- The emergence time of an abrupt start is 0.07 s early (0.93 s for 1.00 s) because the zero-phase filters spread the
  step; gradual onsets are within 0.01 s.
- `Dynamics_Upper/LowerExcursionMean_cents` read 49.5 for 50 (sampled peaks of the filtered component, no gain
  compensation); the asymmetry percentage is unaffected.
- RFC of non-sinusoidal waveforms is that of the 2-15 Hz component: a triangle with true rise / fall 2200 / 733 c/s reads
  1322 / 754 (symmetry 57 % for a true 33 %).
- `Dynamics_DriftRate_cents_per_s` is one slope; a pitch that rises 100 cents in the first second and then stays flat
  gives 13.1 c/s.
- `Modulation_Energy` keeps its column name; it is the half-extent divided by its 75th percentile, clipped at 1.

### Caller-side change required in `gui_pyside6_fixed.py` (D18, not applied here)
Without a selected region the pitch times are re-zeroed to the first valid frame (line 4397) while the audio keeps its
origin (line 4429), so the RMS envelope is read `t[0]` seconds early. Simulated through the module with a true AM lag
of 0: first frame at 0.020 / 0.050 / 0.137 s gives r 0.765 / -0.154 / 0.123 and phase +39.5 / +98.9 / -82.8 degrees;
with the audio cut at `t[0]`: r 0.977 / 0.972 / 0.969, lag 0.000 s, phase within 0.2 degrees.


## Part 3. Core FM and integrated regularity

Regression tests: `tests/audit_2_2_corefm.py` (18 checks). Test signals are synthetic F0 contours at 220 Hz,
200 frames/s, 5.5 Hz and 50 cents of half-extent, 3 s, unless stated. "Before" is VibratoScope 2.1.1 with its default
Core FM definition (`2.0.3+period_sync`). D = desktop Core FM (`Integrated_CoreFMRegularityIndex`), W = `CoreFM_Web099`.

**Switch.** `analyze_integrated_vibrato_regularity` scores a dynamics result whose `definitions_version` starts with
"2.2" with the new definitions (`_analyze_integrated_2_2`). Any other dynamics result (the 2.0.3 compatibility options)
goes to `_analyze_integrated_legacy`, which is the 2.1.1 code unchanged: 2112 exported values on 8 contours, both legacy
definitions, with and without a regularity result, differ by exactly 0 from 2.1.1 (`audit/agent2/fix/check_legacy.py`).
`options["integrated_definition"]` = "2.2" or "legacy" forces one path. `web_corefm.py` has no legacy path.

**Core FM 2.2.0.** Core FM = 0.25 dynamic stability + 0.20 nonlinear regularity + 0.10 phase-slip continuity +
0.45 rolling consistency. The weights are unchanged; they are a convention and were not derived from data (stated in
`Integrated_Notes`, in the figure and in both module docstrings).

---

#### F1. Rolling consistency on edge-trimmed tracks (D1)
- **Function:** `compute_rolling_consistency_2_2` (new), `_analyze_integrated_2_2`.
- **Wrong:** the rolling windows ran over the analytic-signal transients at both ends of the excerpt (rate 11.8 Hz at
  the first sample of a 5.5 Hz sinusoid; first-window instability 66.6-100).
- **Changed:** the 2.2 dynamics tracks are NaN at the ends of each voiced segment; the windows are placed over the span
  where rate and half-extent are finite.
- **Numbers:** perfect sinusoid, D at 1.5 / 3 / 6 / 12 s: 93.7 / 96.3 / 97.9 / 98.6 -> 99.9 / 99.9 / 100.0 / 100.0;
  over the start phase 93.4-96.3 -> 99.9; largest window instability 100 -> below 2.

#### F2. Phase-slip continuity is a function of the slips (D2, D9)
- **Function:** `_analyze_integrated_2_2`.
- **Wrong:** the component stayed at 94-100 for any input (0 / 1 / 2 / 3 slips of 180 degrees: 99.9 / 99.9 / 87.6 /
  98.6); a second "fallback" estimate with another definition counted slip samples (3 / 5 / 10 at 50 / 100 / 200
  frames/s for one slip) and could replace the count alone.
- **Changed:** component = 100 x (1 - slip fraction / 0.20), from the slip detector of the 2.2 dynamics layer. There is
  no fallback path: without slip data the component and the index are NaN.
- **Numbers:** 0 / 1 / 3 slips of 180 degrees: 100.0 / 86.4 / 61.0, counts 0 / 1 / 3; one slip at 100 and 200
  frames/s: count 1 and 1. 30-cent wobble at 1 Hz, 10 cents of noise, 10 % jitter, second harmonic 0.3: 98-100.
- **Meaning:** `Integrated_PhaseContinuityIndex` (and its three duplicate keys) is this component. It can differ from
  `Dynamics_PhaseSlipContinuityIndex`, which also subtracts a term for the typical rate deviation (84.5 for a periodic
  25 %-rise sawtooth with no slip).

#### F3. Web phase continuity on the vibrato-band component (D3)
- **Function:** `web_corefm.phase_continuity`, `region_vibrato_component`.
- **Wrong:** analytic signal of the raw contour after a straight-line detrend, residual against pi/4: a perfect vibrato
  with a 30-cent wobble at 1 Hz gave 19.9, 20 cents of noise 5.6, 20 % continuous-phase jitter 0.5.
- **Changed:** analytic signal of the 2.5-12 Hz component of the region; same detector as the desktop (half-period
  window against the five-period running median, 0.15 cycle, localisation ratio 1.5); index = 100 x (1 - slip fraction
  / 0.20). New key `CoreFM_Web099_PhaseSlipCount` (events).
- **Numbers:** wobble 30 / 50 cents at 1 Hz: 19.9 / 0.0 -> 100.0 / 100.0; noise 20 cents: 5.6 -> 100.0; jitter 20 %:
  0.5 -> 100.0; 1 / 3 slips of 180 degrees: 57.7 / 0.0 -> 86.4 / 57.5 (counts 1 / 3); one slip of 90 degrees: count 1.

#### F4. Regions are scored one by one (D4)
- **Function:** `analyze_integrated_vibrato_regularity_regions` (new; also reached by passing a list of dynamics
  results), `web_corefm.compute_web_corefm`, `score_region`.
- **Wrong:** the GUI joins the selected regions end to end before the dynamics run; every join was scored as
  irregularity. The web index pooled the cycles of all regions.
- **Changed:** one dynamics and one regularity result per region; indices and components are combined with the region
  durations as weights. Regions without a value are left out and named in the notes. New keys
  `Integrated_RegionsTotal`, `Integrated_RegionsScored`, `Integrated_ScoredDuration_s`,
  `CoreFM_Web099_RegionsTotal`, `CoreFM_Web099_RegionsScored`. **Needs the GUI change listed at the end.**
- **Numbers:** perfect sinusoid of 6 s in 1 / 2 / 3 regions: D 96.1 / 89.4 / 85.2 -> 99.9 / 99.9 / 99.9; W 100.0 in all.

#### F5. Vibrato must be present; no reweighting of missing components (D5)
- **Function:** `_analyze_integrated_2_2`, `_core_fm_from_components`, `web_corefm.score_region`, `strict_weighted_mean`.
- **Wrong:** the index was the weighted mean of whatever components were finite: a linear glide scored 50.4, a result
  with one component 100.0, and removing the nonlinear component changed 76.3 into 83.4 without a mark.
- **Changed:** no vibrato detected (dynamics layer; web: vibrato component below 10 cents of half-extent) gives NaN and
  the label `no_vibrato_detected`. All four components are required: a missing one gives NaN, the label
  `not_available` and the reason in `Integrated_CoreFMNote` / `CoreFM_Web099_Note`. The sum without nonlinear
  regularity (weights 0.3125, 0.125, 0.5625) is exported as `Integrated_CoreFMThreeComponentIndex`.
- **Numbers:** straight tone + 3 cents of noise 22.3 -> NaN; glide 50.4 -> NaN; random walk 42.3 -> NaN; excerpt of
  1.0 s (the nonlinear index is NaN): 87.8 -> NaN, three-component index 99.9.
- **Meaning:** Core FM can be NaN where 2.1.1 gave a number.

#### F6. Dynamic stability from all samples with vibrato (D6)
- **Function:** `compute_dynamic_stability_2_2` (new).
- **Wrong:** CVs of the longest stable run, which is selected for being stable: the component rose again with more
  irregularity (jitter 20 / 30 / 40 %: 64.3 / 66.5 / 69.0; noise 60 / 90 cents: 43.0 / 55.6).
- **Changed:** 100 x [0.40 (1 - CVrate/20) + 0.35 (1 - CVextent/35) + 0.25 (1 - fragmentation/100)] with the CVs over
  every sample where vibrato is present. New keys `Integrated_DynamicStabilityCVRate_%`, `..._CVExtent_%`.
- **Numbers:** jitter 20 / 30 / 40 / 50 %: 63.6 / 44.6 / 38.2 / 32.2; extent variability 40 / 60 / 80 %: 67.9 / 59.3 /
  44.5; noise 30 / 45 / 60 cents: 73.8 / 50.3 / 39.0.
- **Meaning:** `Integrated_Component_DynamicStability` is no longer equal to `Integrated_StabilityIndex` (the
  stable-region index of the dynamics layer). In the first version of this fix a ramp inside the selection counted as
  extent variability; F16 measures the variability about a slow trend.

#### F7. AM/FM locking needs measurable AM and is outside every index (D7)
- **Function:** `_analyze_integrated_2_2`.
- **Wrong:** a constant-amplitude tone gave PLV 0.075 from an AM component of 0.008 dB, and the Extended index fell
  from 96.8 to 87.9 because audio was supplied.
- **Changed:** PLV, lag and coupling r are reported only when the AM component has SD >= 0.10 dB where vibrato is
  present (`am_min_sd_db`; label `no_measurable_am` otherwise; new keys `Integrated_AMComponentSD_dB`,
  `Integrated_AMMeasurable`). Excursion balance and AM/FM locking are descriptors and enter no index.
- **Numbers:** constant amplitude: PLV 0.075 -> not reported; 15 % AM: PLV 1.00; Core FM 99.93 in both and without audio.
- **Meaning:** `Integrated_ExtendedVibratoOrganizationIndex` and `Integrated_RegularityIndex` are kept and equal Core
  FM. `Integrated_Component_ExcursionBalance` and `..._AMFMPhaseLocking` are still exported as descriptors.

#### F8. Web local perturbation between whole cycles (D8)
- **Function:** `web_corefm.same_anchor_perturbation_percent` (new).
- **Wrong:** successive differences of overlapping windows (2.05 % where consecutive cycles give 3.54 %).
- **Changed:** mean of the peak-anchored and trough-anchored series.

#### F9. Rolling excursion asymmetry with one definition (D10)
- **Function:** `compute_rolling_upper_lower_excursion(require_both_extrema=True)`.
- **Changed:** a window needs a peak and a trough; otherwise NaN. Symmetric 2.2 Hz sinusoid: +/-17.5 % -> at most 1 %.

#### F10. No cap (D11)
- **Wrong:** stability 55.1 -> 54.9 at fragmentation 80 moved Core FM from 86.55 to 69.90.
- **Changed:** removed in 2.2; fragmentation acts through dynamic stability. `...UncappedIndex` equals the index and
  the adjustment notes are empty.

#### F11. Rolling consistency independent of the step (D12)
- **Function:** `compute_rolling_consistency_2_2`, `web_corefm.rolling_consistency`.
- **Changed:** the change of the window mean is taken against a second window 0.10 s earlier (`rolling_delta_lag_s`),
  for every window; a window without all four terms is NaN.
- **Numbers:** rate drift of 3 Hz in 4 s, step 0.02 / 0.10 / 0.25 s: 95.2 / 94.4 / 92.6 -> 95.5 / 95.5 / 95.4.

#### F12. One set of labels
- Desktop 2.2 and web: >= 85 high, >= 70 moderately high, >= 55 moderate, >= 40 low-to-moderate, else low regularity;
  `no_vibrato_detected`, `not_available`. The web thresholds were 80 / 65 / 50. Desktop labels lose the word
  "integrated" (`high_regularity`, ...). The legacy path keeps its labels.

#### F13. Web: region filtering, sample entropy, strict components
- The straight line through a region is removed before the band-pass and the first and last period are not used:
  SampEn excess of a perfect vibrato after a note 700 cents lower 0.022 -> below 0.005.
- `sample_entropy_delay` returns NaN when no template of length m + 1 matches (it returned log(B)).
- SampEn excess is NaN when the reference is not available (it was the observed SampEn).
- `CoreFM_Web099` keeps its name; its values no longer equal those of the web application 0.9.9.

#### F14. Duplicate keys named
- `Integrated_Notes` lists the keys that hold the same value. New key `Integrated_DefinitionsVersion` ("2.2.0" or "2.1").

#### F15. Figure (`plot_integrated_regularity_panel`)
- One title line and one file-name line above the panels (the two-line title covered the panel titles).
- No background image: axes follow the data (time axis no longer forced to start at 0).
- FM in cents and AM in dB on their own axes, drawn only where the tracks are trusted; AM axis at least +/-0.5 dB;
  "No measurable amplitude modulation" stated when so.
- Stability trace drawn only where vibrato is present (no ripple at the ends).
- Asymmetry axis symmetric about zero, at least +/-20 %, with its formula.
- Four Core FM bars with their weights; a missing component is written "not available" instead of a bar of 0.
- Gauge "Core FM regularity", label without "integrated"; table values on one line; footer wrapped; fixed image size
  5550 x 3420 px.
- Before / after: `audit/agent2/fix/before_fig*.png`, `after_fig*.png`, `afterlegacy_fig*.png`.

---

### Index values after F1-F15 (superseded by the table of the second round below)

| Input | Desktop Core FM | dyn / nonlinear / phase / rolling | Web099 | dyn / nonlinear / phase / rolling |
|---|---|---|---|---|
| perfect sinusoid | 99.9 | 99.9 / 100.0 / 100.0 / 99.9 | 100.0 | 100.0 / 100.0 / 100.0 / 100.0 |
| rate jitter 2 % | 97.5 | 96.8 / 96.6 / 100.0 / 97.8 | 97.2 | 97.0 / 94.8 / 100.0 / 97.8 |
| rate jitter 5 % | 93.2 | 92.0 / 88.8 / 100.0 / 94.3 | 92.8 | 92.3 / 86.1 / 100.0 / 94.5 |
| rate jitter 10 % | 87.0 | 83.6 / 81.6 / 100.0 / 88.4 | 85.4 | 82.6 / 74.2 / 100.0 / 88.7 |
| rate jitter 20 % | 74.0 | 63.6 / 72.3 / 97.3 / 75.4 | 75.9 | 73.0 / 63.3 / 100.0 / 77.8 |
| extent variability 5 % | 97.2 | 95.9 / 98.8 / 100.0 / 96.7 | 97.1 | 96.5 / 96.8 / 100.0 / 96.9 |
| extent variability 10 % | 94.5 | 91.9 / 97.3 / 100.0 / 93.4 | 93.9 | 93.0 / 92.1 / 100.0 / 93.9 |
| extent variability 20 % | 88.8 | 83.8 / 93.6 / 100.0 / 86.9 | 86.0 | 80.5 / 81.8 / 100.0 / 87.9 |
| extent variability 40 % | 76.0 | 67.9 / 79.2 / 98.8 / 74.0 | 75.6 | 70.0 / 69.4 / 99.8 / 76.1 |
| white F0 noise 2 c | 96.2 | 98.2 / 87.0 / 100.0 / 98.4 | 96.4 | 95.7 / 96.3 / 100.0 / 96.1 |
| white F0 noise 5 c | 93.6 | 95.5 / 82.3 / 100.0 / 96.1 | 91.0 | 89.3 / 90.3 / 100.0 / 90.3 |
| white F0 noise 10 c | 87.7 | 91.1 / 67.2 / 100.0 / 92.2 | 81.6 | 78.3 / 79.2 / 100.0 / 80.4 |
| white F0 noise 20 c | 78.2 | 82.5 / 47.3 / 100.0 / 84.7 | 67.8 | 60.1 / 64.9 / 100.0 / 66.2 |
| 1 phase slip of 180 degrees | 82.3 | 72.5 / 81.2 / 86.4 / 87.3 | 86.5 | 86.0 / 96.4 / 86.4 / 82.4 |
| 3 phase slips of 180 degrees | 63.9 | 56.4 / 75.4 / 61.0 / 63.5 | 67.2 | 79.3 / 88.4 / 57.5 / 53.3 |
| rate 4.5 / 5.5 / 6.5 / 7.5 Hz | 99.9 / 99.9 / 100.0 / 99.3 | nonlinear 96.7 at 7.5 Hz | 100.0 / 100.0 / 99.9 / 100.0 | |
| half-extent 20 / 50 / 100 c | 99.9 / 99.9 / 99.9 | | 100.0 / 100.0 / 100.0 | |
| duration 1 / 1.5 / 3 / 6 / 12 s | NaN / 99.9 / 99.9 / 100.0 / 100.0 | at 1 s nonlinear is NaN | NaN / 100.0 / 100.0 / 100.0 / 100.0 | at 1 s rolling is NaN |

The indices are monotonic in jitter, extent variability and noise (means over seeds). The lowest value reached by the
strongest irregularity of the table is 64-78; random 4-7 Hz band noise of 40 cents scores D 43-55 and W 36-53.

### Not changed
- **Band-limited noise in the vibrato band is scored, not rejected** (D 42.6-54.6, W 35.9-52.6 on three seeds). It has
  the half-extent and the rate of a vibrato; a presence test that rejects it also rejects a very irregular vibrato.
- **Short excerpts.** Core FM needs the nonlinear index (NaN in the corrected `regularity.py` for too few cycles: NaN at 1.0 s, a value from about
  1.2 s at 5.5 Hz) and 0.5 s of trimmed tracks. Below that it is NaN and the three-component index is given.
- **Nonlinear regularity falls fast with tracker noise** (87.0 at 2 cents, 47.3 at 20 cents) and is 75.9 for a periodic
  contour with a second harmonic of 0.3; it comes from `regularity.py`.
- **Web index and slow pitch movement.** A 30 / 50-cent wobble at 1 Hz lowers W to 94.6 / 91.0 through the cycle
  half-extents measured on the raw contour (cycle model); the phase component is 100.
- **AM floor.** 0.10 dB is a convention: a 1 % AM (SD 0.045 dB, PLV 0.99) is not reported.
- **Web presence floor.** A straight tone with white noise of 20 cents per frame or more passes the 10-cent floor and
  is scored (low).
- The legacy path keeps every defect of the audit by design.

### Caller-side changes required in `gui_pyside6_fixed.py` (not applied here)
See the final report of this audit for the exact lines. In short: default `corefm_definition` = "2.2" (integrated
layer from the default dynamics run); "2.0.3" and "2.0.3+period_sync" keep the second dynamics run with
`DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS`; with more than one selected region and the 2.2 definition, one regularity and
one dynamics run per region, passed as lists. `regularity.py` has no 2.0.3 mode: with a regularity result of 2.2 the
"2.0.3" Core FM of the GUI is not the published value (it is when no regularity result is passed).

---

# Second round (grid of 69 synthetic voices through the GUI)

"Before" in this part is the state after F1-F15 (`audit/me/out22/grid_results.csv`); "after" is
`audit/me/tmp_agent2/grid_results.csv` and `tmp_agent2b` (same WAV files, same GUI pipeline). The nonlinear component
comes from `regularity.py`, which other corrections changed between the two runs; it is listed apart.

#### F16. Variability about a slow trend (dynamic stability, rolling CVs; desktop and web)
- **Function:** `slow_trend`, `compute_dynamic_stability_2_2`, `compute_rolling_consistency_2_2` (desktop);
  `cycle_trend`, `detrended_cv_percent`, `stable_cycle_subset`, `rolling_consistency`, `score_region` (web).
- **Wrong:** the CVs of rate and half-extent were taken about the mean of the whole selection, so a linear extent ramp
  or rate drift without any cycle-to-cycle variation scored like 30 % of extent variability.
- **Changed:** the CVs are the SD about a slow trend divided by the mean. Desktop: local straight line over 5 vibrato
  periods on the 100 Hz tracks (`trend_window_cycles`; Savitzky-Golay of order 1, each run of vibrato on its own).
  Web: straight line through the cycles within 5 periods, never across an interruption; the stable core is also
  defined about the trend. The same residual gives the CVs of the rolling windows; the window-to-window change is
  still taken on the track itself, so a ramp or drift enters the index there, and only there.
- **Reported apart:** `Integrated_RateTrendRange_%`, `Integrated_ExtentTrendRange_%` (95th - 5th percentile of the
  trend, percent of the mean), `Integrated_TotalCVRate_%`, `Integrated_TotalCVExtent_%` (CVs about the mean, the
  former definition), and the existing `Integrated_RollingRateDrift_Hz_per_s` / `...ExtentDrift_cents_per_s`.
- **Numbers (GUI, Praat; D = desktop, W = web):**

| File | D Core FM | D dynamic stability | D rolling | W Core FM | W dynamic stability | trend range rate / extent (%) |
|---|---|---|---|---|---|---|
| extramp_50to30 | 93.8 -> 98.1 | 86.2 -> 99.6 | 97.6 -> 99.4 | 94.8 -> 99.5 | 87.3 -> 99.8 | 0.2 / 42.2 |
| extramp_30to50 | 93.5 -> 98.0 | 85.8 -> 99.7 | 97.6 -> 99.4 | 94.5 -> 99.4 | 87.0 -> 99.8 | 0.2 / 43.2 |
| extramp_50to10 | 84.6 -> 95.6 | 64.8 -> 99.5 | 93.2 -> 98.5 | 88.8 -> 98.8 | 72.8 -> 99.7 | 0.2 / 110.6 |
| extramp_10to50 | 84.3 -> 95.6 | 64.5 -> 99.5 | 92.6 -> 98.4 | 88.3 -> 98.6 | 72.7 -> 99.7 | 0.3 / 117.5 |
| ratedrift_5to5.5 | 97.1 -> 99.2 | 94.5 -> 99.6 | 99.2 -> 99.7 | 96.9 -> 98.7 | 95.2 -> 99.9 | 8.3 / 0.4 |
| ratedrift_5to6.0 | 94.5 -> 97.6 | 89.5 -> 99.5 | 98.4 -> 99.6 | 93.9 -> 97.5 | 90.7 -> 99.9 | 15.9 / 0.5 |
| ratedrift_5to7.0 | 90.8 -> 96.6 | 80.6 -> 99.2 | 97.2 -> 99.3 | 89.3 -> 95.8 | 83.1 -> 99.8 | 29.3 / 1.2 |
| onset1s | 91.2 -> 96.1 | 83.7 -> 89.8 | 97.1 -> 97.0 | 97.0 -> 99.3 | 94.7 -> 99.8 | 0.9 / 32.1 |
| onset2s | 92.6 -> 94.5 | 79.8 -> 86.5 | 95.1 -> 94.1 | 94.6 -> 98.1 | 93.6 -> 99.8 | 1.0 / 37.0 |

  What is left below 100 for the extent ramps and rate drifts on the desktop is the nonlinear component of
  `regularity.py` (81.7-92.3 for the ramps, 85.5-97.0 for the drifts). The onsets keep a lower dynamic stability
  because the half-extent rises within a few cycles there, which a five-period line does not follow.
  Rows with cycle-to-cycle variability (means of three files; dynamic stability, then Core FM):

| Files | D dynamic stability | D Core FM | W dynamic stability | W Core FM |
|---|---|---|---|---|
| ratejit 2 / 5 / 10 / 20 % | 97.1 / 92.9 / 85.5 / 70.8 -> 97.5 / 93.8 / 87.5 / 74.3 | 97.9 / 94.0 / 88.4 / 77.2 -> 97.9 / 94.5 / 89.1 / 78.7 | 97.3 / 93.2 / 82.9 / 70.7 -> 97.7 / 94.3 / 87.1 / 75.0 | 97.5 / 93.6 / 86.6 / 75.6 -> 97.7 / 94.0 / 87.7 / 76.9 |
| extjit 5 / 10 / 20 / 40 % | 96.6 / 93.5 / 87.1 / 74.2 -> 97.4 / 94.9 / 90.0 / 79.9 | 97.9 / 95.8 / 91.6 / 81.6 -> 98.1 / 96.2 / 92.4 / 82.9 | 96.5 / 93.0 / 82.6 / 70.7 -> 97.3 / 94.6 / 89.1 / 78.8 | 97.4 / 94.6 / 87.8 / 78.0 -> 97.6 / 95.1 / 89.7 / 80.1 |
| noise 2 / 5 / 10 / 20 c | 97.5 / 94.2 / 90.0 / 82.0 -> 97.8 / 94.7 / 90.9 / 83.5 | 96.4 / 93.0 / 87.3 / 78.0 -> 98.4 / 95.0 / 88.7 / 79.6 | 96.6 / 91.8 / 82.9 / 69.2 -> 97.0 / 92.7 / 86.0 / 69.6 | 97.1 / 92.9 / 85.7 / 73.7 -> 97.2 / 93.2 / 86.5 / 73.3 |

  The desktop Core FM of the noise rows also moved with the nonlinear component (89.1 / 81.7 / 67.2 / 47.5 ->
  98.5 / 91.2 / 73.5 / 54.3, from `regularity.py`). About 85 % of the cycle-to-cycle variability is kept after the
  trend (a five-period line follows the slowest part of a random sequence). Dynamic stability and Core FM stay
  monotonic in jitter, extent variability and noise, in both indices.
- **Meaning:** `Integrated_DynamicStabilityCVRate_%` / `...CVExtent_%` are now CVs about the trend.

#### F17. Web phase component with short gaps in every cycle
- **Function:** `web_corefm._bridge_short_gaps`, `score_region`.
- **Wrong:** for h2_40 (sin + 0.4 cos2) the outlier filter of the GUI (`filters.filter_pitch_outliers`) removes the 4-5
  frames (20-25 ms) of the deep trough of every cycle: 103 of 797 frames, 22 gaps. The phase component needs a voiced
  stretch of three periods; the longest was 32 frames (0.9 period), so it was NaN and the index "not available".
- **Changed:** for the phase component, gaps of at most 0.03 s (`MAX_BRIDGED_GAP_S`, the limit of the dynamics layer) are
  bridged by a straight line before the band-pass. The detector is in `web_corefm.py` and calls no dynamics code.
- **Numbers:** h2_40: `CoreFM_Web099` NaN -> 99.8, phase NaN -> 100.0; h2_10 / h2_20 unchanged (99.9 / 99.9).
  A gap longer than 0.03 s in every cycle still gives "not available, missing: phase continuity".
- **Not in these files:** the removal of real troughs by the outlier filter.

#### F18. Web: an interruption of the vibrato is fragmentation
- **Function:** `web_corefm.cycle_groups`, `stable_cycle_subset`, `cycle_trend`.
- **Changed:** cycles whose centres are more than 1.5 periods apart belong to different stretches; a stable run and a
  trend fit end there. Two or three stretches give `CoreFM_Web099_Fragmentation` above zero (frag1 0.0 -> 40.0,
  frag2 57.5 -> 61.2).
- **Consequence of F16:** the web rolling consistency no longer falls at the edges of an interruption (frag1 94.9 ->
  99.8, frag2 75.9 -> 99.8), so the web index of an interrupted vibrato is higher than before (frag1 92.6 -> 96.7,
  frag2 83.3 -> 94.5; desktop 82.4 -> 84.9 and 67.4 -> 73.3). In the web index an interruption acts only through
  fragmentation (a quarter of dynamic stability).

#### Index values after the second round (synthetic contours, means of 6 seeds where random)

| Input | Desktop Core FM | dyn / nonlinear / phase / rolling | Web099 | dyn / nonlinear / phase / rolling |
|---|---|---|---|---|
| perfect sinusoid | 99.9 | 99.9 / 100.0 / 100.0 / 99.9 | 100.0 | 100.0 / 100.0 / 100.0 / 100.0 |
| rate jitter 2 % | 97.5 | 97.2 / 96.1 / 100.0 / 97.7 | 97.4 | 97.5 / 95.1 / 100.0 / 97.8 |
| rate jitter 5 % | 92.8 | 92.9 / 85.5 / 100.0 / 94.3 | 93.3 | 93.7 / 86.7 / 100.0 / 94.6 |
| rate jitter 10 % | 86.8 | 85.5 / 78.2 / 100.0 / 88.4 | 86.4 | 86.0 / 74.6 / 100.0 / 88.9 |
| rate jitter 20 % | 74.2 | 69.3 / 65.6 / 98.2 / 75.5 | 76.4 | 74.9 / 62.9 / 100.0 / 78.1 |
| extent variability 5 % | 97.4 | 96.7 / 98.7 / 100.0 / 96.7 | 97.3 | 97.3 / 97.0 / 100.0 / 97.0 |
| extent variability 10 % | 94.7 | 93.4 / 96.2 / 100.0 / 93.5 | 94.4 | 94.6 / 92.5 / 100.0 / 94.0 |
| extent variability 20 % | 89.3 | 86.9 / 92.3 / 100.0 / 87.0 | 88.0 | 88.0 / 82.0 / 100.0 / 88.0 |
| extent variability 40 % | 77.4 | 73.8 / 77.5 / 100.0 / 74.3 | 77.3 | 75.9 / 69.7 / 99.8 / 76.5 |
| white F0 noise 2 c | 98.5 | 98.3 / 98.3 / 100.0 / 98.4 | 96.6 | 96.1 / 96.5 / 100.0 / 96.1 |
| white F0 noise 5 c | 95.0 | 95.8 / 89.3 / 100.0 / 96.1 | 91.3 | 90.3 / 90.6 / 100.0 / 90.3 |
| white F0 noise 10 c | 87.1 | 91.7 / 63.3 / 100.0 / 92.2 | 82.3 | 80.1 / 79.8 / 100.0 / 80.6 |
| white F0 noise 20 c | 77.8 | 83.7 / 43.4 / 100.0 / 84.8 | 68.8 | 64.1 / 64.7 / 100.0 / 66.3 |
| 1 phase slip of 180 degrees | 82.7 | 74.9 / 84.3 / 86.4 / 85.5 | 85.0 | 86.7 / 96.6 / 86.4 / 78.6 |
| 3 phase slips of 180 degrees | 62.8 | 58.1 / 70.7 / 61.0 / 62.4 | 63.5 | 73.1 / 82.0 / 57.5 / 51.3 |

Tests added to `tests/audit_2_2_corefm.py` (21 checks in all): `test_slow_trend_is_not_cycle_to_cycle_variability`,
`test_web_phase_with_a_short_gap_in_every_cycle`, `test_web_interruption_is_fragmentation_not_variability`.


## Part 4. Modulation shape and complexity panel

### Modulation shape (`vibrato_modulation_shape.py`) and complexity panel (`vibrato_complexity.py`) - 2.2.0

Test signal unless stated: F0 = 220 Hz x 2^(cents/1200); modulator 5.5 Hz, 50 cents half-extent, 3 s, 100 Hz contour, program path (`analyze_vibrato_dynamics` -> `analyze_modulation_shape_from_dynamics` with the GUI options). Regression checks: `tests/audit_2_2_modulation_shape.py` (15 checks).

#### S1. Window leakage reported as a "second modulation component"
- Function: `compute_modulation_spectrum`.
- Wrong: the second component was the largest bin more than 0.6 Hz from the dominant one, and the dominant band was +/-0.5 Hz, while the Hann main lobe is +/-2/T Hz wide (0.67 Hz at 3 s, 2 Hz at 1 s). A pure sinusoid therefore always had a "second frequency" at the dominant +/-0.6 Hz, and the ratio, purity and band fraction depended on the excerpt duration.
- Changed: all bands follow the main lobe measured on the window itself (`_window_leakage_properties`). The dominant band is the main lobe. A second component must be a local maximum at least 1.5 main-lobe half-widths away and above 3 x the highest side lobe (-27 dB for Hann; option `second_leakage_margin`). If none exists, `second_mod_freq_hz`, `second_power` and `second_band_power_fraction` are NaN, the ratio is 0 and the purity 1; if the excerpt is too short to search at all, ratio and purity are NaN.
- Before -> after, pure sinusoid: 1 s: second 4.88 Hz, ratio 0.312, purity 0.762, band fraction 0.598 -> no second, 0, 1, 0.9995. 3 s: second 6.10 Hz, ratio 0.0029 -> no second, 0. A real 20 % second harmonic in a 1-s excerpt: "second" 4.88 Hz, ratio 0.312 -> 11.04 Hz, ratio 0.040.
- Meaning: `second_*` can now be NaN ("no component above the leakage level"). `dominant_band_power_fraction` is the main-lobe fraction (wider than 0.5 Hz for excerpts shorter than 4 s).

#### S2. Rolling window too short for what it reports
- Function: `compute_rolling_modulation_shape`.
- Wrong: a 0.8-s Hann window (main lobe +/-2.5 Hz) with 0.5/0.6-Hz bands; a perfect sinusoid plotted as band fraction 0.49, purity 0.70, entropy 0.56, and a 20 % second harmonic did not change the purity (0.703).
- Changed: the window is at least `rolling_min_periods` = 6 vibrato periods (1.09 s at 5.5 Hz; a longer user value is kept); the main-lobe-aware bands of S1 are used; windows that reach into the edge guard (S4) are not computed. New outputs `rolling_window_s_used`, `rolling_window_periods` (`ModShape_RollingWindow_s`, `ModShape_RollingWindowPeriods`).
- Before -> after, pure sinusoid: band fraction 0.491 -> 0.999; purity 0.703 -> 1.000; entropy 0.556 -> 0.003. With 20 % H2: purity 0.703 -> 0.962 (truth 1/1.04 = 0.9615).
- Meaning: the rolling track is shorter (it starts and ends 0.5 s + half a window from the excerpt ends) and is empty for excerpts shorter than about 2.1 s at 5.5 Hz. The rolling values are not used by the labels.

#### S3. Harmonic content measured after the vibrato band-pass
- Functions: `analyze_vibrato_modulation_shape`, `compute_modulation_spectrum`.
- Wrong: the spectrum was computed on `vibrato_component_cents` (2-15 Hz band-pass and 61-ms smoothing), so the second harmonic was attenuated increasingly with rate and removed above 7.5 Hz; the third harmonic was outside the band above 5 Hz.
- Changed: the spectrum and the rolling track use the de-drifted, not band-passed contour (`residual_cents`; option `spectrum_source="vibrato_band"` restores the old input). The dominant component is still searched in [min, max] modulation frequency, but the analysis band extends to `harmonic_band_factor` = 3.5 x the dominant frequency (at most 0.45 fs). New outputs `analysis_band_high_hz`, `mainlobe_halfwidth_hz`.
- Before -> after, H2/H1 power ratio of a 20 % second harmonic (truth 0.0400):

  | rate (Hz) | 4.5 | 5.5 | 6.5 | 7.0 | 7.4 | 8.0 |
  |---|---|---|---|---|---|---|
  | 2.1.1 | 0.0371 | 0.0330 | 0.0216 | 0.0132 | 0.0061 | 0.0030 (leakage at 7.40 Hz) |
  | 2.2.0 | 0.0400 | 0.0400 | 0.0400 | 0.0400 | 0.0400 | 0.0400 (15.99 Hz) |

- Meaning: power fractions, entropy, centroid and bandwidth are now relative to the band [min, max(max, 3.5 x rate)], not to 2-15 Hz, and include F0 noise above 15 Hz. Values are not comparable with 2.1.1.

#### S4. Edge transient of the reference line inside the cycle shapes
- Function: `compute_cycle_waveform_similarity` (`edge_guard_s`), `_fundamental_phase`.
- Wrong: the de-drifted contour is wrong near the excerpt ends (first residual samples -9 ... -83 cents for a true +50 ... -50); these cycles were kept (cycle maxima 57.0, 57.7, 56.3 cents for a 50-cent sinusoid) and produced false asymmetry.
- Changed: cycles closer than `edge_guard_s` = 0.5 s to either end are not used. Cycle boundaries come from the phase of the fundamental (0.5-1.5 x dominant frequency) of the analysed contour, with the guard zones faded before filtering. With fewer than 3 cycles left the label is `insufficient_data`, reliability `low`, and all cycle-shape values are NaN.
- Before -> after, pure sinusoid (truth 0 %): above/below asymmetry 12.5 % (1 s), 6.95 % (2 s), 2.29 % (3 s) -> NaN / 0.00 % / 0.00 %; crest/trough 14.4 %, 3.26 %, 1.27 % -> NaN / -0.01 % / 0.01 %.
- Meaning: excerpts shorter than about 1.6 s at 5.5 Hz give no cycle-shape values. `n_shape_cycles` is smaller than before (15 -> 10 for 3 s). New output `edge_guard_s`.

#### S5. Cycle resampling in instantaneous phase removed part of the harmonics
- Function: `compute_cycle_waveform_similarity`.
- Wrong: each cycle was resampled uniformly in the Hilbert phase of the band-passed signal; when the cycle contains harmonics this phase is not linear in time and the resampling flattens them. Sine-template r of cos + 0.2 cos 2x was 0.9944; the exact value is 1/sqrt(1.04) = 0.9806.
- Changed: cycles are resampled uniformly in time between consecutive 2 pi crossings of the fundamental phase (cubic interpolation).
- Before -> after: sine-template r 0.9944 -> 0.9806; NRMSE 0.078 -> 0.144. Rate jitter of 20 % still gives r = 1.000 for a sinusoidal cycle.

#### S6. Harmonic amplitudes of the cycle (new)
- Function: `_cycle_harmonic_model`.
- Added: harmonics 1..K (K <= 5, limited to 0.45 fs) are measured in every cycle, referred to the phase of the fundamental and averaged. Outputs: `fundamental_amplitude_cents`, `harmonic2_amplitude_ratio`, `harmonic2_phase_rad`, `harmonic3_amplitude_ratio`, `harmonic_distortion_thd` (sqrt(sum A_k^2, k >= 2) / A_1), `harmonic_distortion_noise_floor`, `harmonics_used` (`ModShape_FundamentalAmplitude_cents`, `ModShape_Harmonic2AmplitudeRatio`, `ModShape_Harmonic2Phase_rad`, `ModShape_Harmonic3AmplitudeRatio`, `ModShape_HarmonicDistortionTHD`, `ModShape_HarmonicDistortionNoiseFloor`, `ModShape_HarmonicsUsed`). Ratios are corrected for noise bias with the standard error across cycles. A harmonic above 0.45 fs is NaN, not 0.
- Test values: 20 % H2 -> 0.2000 (4.5-8 Hz: 0.1996-0.2005; 14 Hz: 0.195); phase of H2 for cos + 0.2 cos 2x: 0.000 rad, for sin + 0.2 sin 2x: 1.572 rad (truth pi/2); H3/H1 of a symmetric triangle 0.111 (truth 1/9); pure sinusoid THD 0.000.

#### S7. Rise/fall asymmetry destroyed by F0 noise and dependent on the sampling rate
- Function: `_cycle_harmonic_model`, `_rise_fraction_10_90` (replaces the sample-difference measure of `compute_modulation_asymmetry` in the main analysis).
- Wrong: mean of positive vs negative sample-to-sample differences of the unfiltered contour. For a rise fraction of 0.7 (truth 80 %): 71.8 % without noise, 34.3 % with 5 cents and 9.9 % with 10 cents of white noise; 61.9 / 71.8 / 76.4 % at 50 / 100 / 200 Hz.
- Changed: new output `rise_fraction` = 10-90 % rise time / (rise time + 90-10 % fall time) of the harmonic model of the mean cycle; `slope_rise_fall_asymmetry_percent` = 200 (1 - 2 rise_fraction) = (rise slope - fall slope) / mean slope x 100.
- Before -> after, rise fraction 0.7: |80| -> 71.8 % becomes -81.3 % (rise fraction 0.703); with 5 / 10 cents noise 34.3 / 9.9 % -> -81.6 / -80.6 %; at 50 / 100 / 200 Hz: rise fraction 0.694 / 0.703 / 0.703.
- Meaning: see S8 for the sign. New key `ModShape_RiseFraction`.

#### S8. Unsigned asymmetries
- Functions: `_cycle_harmonic_model`, `compute_modulation_asymmetry`.
- Wrong: all three percentages were absolute values; slow rise and fast rise, or sharper crest and sharper trough, gave the same number.
- Changed: signed, computed on the harmonic model of the mean cycle about the cycle mean.
  - `crest_trough_asymmetry_percent` = (crest - |trough|) / mean of both x 100; positive = larger upward excursion (true extrema of the model cycle, no longer the 5th/95th percentiles).
  - `pos_neg_asymmetry_percent` = (mean height above the mean - mean depth below) / mean of both x 100; positive = higher and shorter upper part.
  - `slope_rise_fall_asymmetry_percent`: positive = rise faster than fall.
- Before -> after: rise fraction 0.7 / 0.3: 71.8 / 68.1 % -> -81.3 / +81.2 %. cos + 0.2 cos 2x and its mirror image (truth +/-40 %): 39.0 / 38.3 % -> +40.0 / -40.0 %; above/below 26.3 / 21.4 % -> +23.8 / -23.8 % (exact value of this definition 23.83 %).
- Meaning: the three `*_asymmetry_percent` columns (`ModShape_PosNegAsymmetry_%`, `ModShape_CrestTroughAsymmetry_%`, `ModShape_RiseFallSlopeAsymmetry_%` and aliases) keep their names and are now signed; take the absolute value to compare with 2.1.1 files. `positive/negative_excursion_mean_cents` are now measured about the cycle mean on the model cycle.

#### S9. Waveform similarity and sine-template fit looked good on noise
- Functions: `compute_cycle_waveform_similarity`, `analyze_vibrato_modulation_shape`, `classify_modulation_shape`.
- Wrong: each cycle was correlated with a template that contained it; the index mapped r = 0 to 50; the sine fit of an average of phase-aligned noise is high by construction. Noise-only contour: similarity index 71-73 / 100, sine-template r 0.86-0.96, reliability "good".
- Changed: leave-one-out similarity (median of the other cycles); `waveform_similarity_index` = 100 x max(mean r, 0); sine-template values, harmonic ratios and asymmetries are NaN when no repeated cycle exists (similarity < 0.55, or < 0.78 with a dominant band fraction < 0.35); reliability is "low" in that case, "moderate" below 5 cycles or below similarity 0.78.
- Before -> after, noise only (40 seeds): index 71-73 -> 15-58 (mean 29); sine-template r 0.86-0.96 -> NaN; reliability good -> low (40/40); label `complex_or_irregular` or `weak_modulation`. Pure sinusoid: index 99.9 -> 100.0, reliability good.
- Meaning: `waveform_similarity_mean/index` are lower than in 2.1.1 for noisy contours; `waveform_similarity_sd` is NaN (not 0) with one cycle.

#### S10. Labels called noise and rate jitter a shape
- Function: `classify_modulation_shape`.
- Wrong: a sinusoidal vibrato with 10 cents of F0 noise was `regular_non_sinusoidal` (8/8, NRMSE 0.046 > 0.030), with 20 % rate jitter `multicomponent_organized` (6/8), and a pure sinusoid of 1 s `multicomponent_organized`.
- Changed: the label depends on cycle repeatability and on the harmonic distortion compared with its noise floor: `regular_non_sinusoidal` needs THD >= 0.05 and >= 2 x the floor; `sinusoidal_like` needs THD < 0.05; `mixed_shape` when the distortion cannot be separated from the floor; `moderately_organized` for similarity 0.55-0.78; `complex_or_irregular` below. The spectral descriptors are no longer used for the label (their arguments remain). `multicomponent_organized` is no longer issued. The weak-modulation threshold (8 cents) applies to the amplitude of the fundamental.
- Before -> after: sinusoid + 10 cents noise: `regular_non_sinusoidal` 8/8 -> `sinusoidal_like` 17/20, `mixed_shape` 3/20; 20 % jitter: `multicomponent_organized` 6/8 -> `sinusoidal_like` 11/12; 20 % H2 and the asymmetric triangle (also with 5 cents noise): `regular_non_sinusoidal` as before.

#### S11. "Dominant bin fraction" depended on the zero padding
- Function: `compute_modulation_spectrum`.
- Wrong: the fraction of one zero-padded FFT bin: 0.3875 / 0.1938 / 0.0490 / 0.0122 for padding factors 1 / 2 / 8 / 32.
- Changed: `dominant_power_fraction` is the main-lobe band fraction (identical to `dominant_band_power_fraction`); `top_component_power_fractions` are main-lobe fractions too.
- Before -> after: 0.0490 -> 0.9995 for any padding factor; with 20 % H2: 0.9615 and 0.0385.
- Meaning: `dominant_power_fraction`, `ModShape_DominantPowerFraction` changed definition. The spectrum CSV keeps `power_fraction` (per bin) and gains `power_db_re_peak`.

#### S12. Spectral entropy and bandwidth depended on rate grid and duration
- Function: `compute_modulation_spectrum`.
- Wrong: entropy on a fixed 0.5-Hz grid from 2 Hz: floor 0.19-0.22 for a pure sinusoid, 18 % change with the position of the rate on the grid, 0.494 at 1 s; bandwidth of a pure sinusoid 0.586 Hz (1 s) to 0.096 Hz (6 s).
- Changed: entropy bins are one main lobe wide and centred on the dominant frequency; the window contribution is subtracted from the bandwidth variance.
- Before -> after, pure sinusoid: entropy 0.189-0.223 (3 s), 0.494 (1 s) -> 0.002, 0.003; bandwidth 0.586 / 0.196 / 0.096 Hz (1 / 3 / 6 s) -> 0.000 Hz at every duration. With 20 % H2 the bandwidth is 1.058 Hz (exact two-component value 1.058 Hz).
- Meaning: entropy now has floor 0 for one component; it is normalized by the number of main-lobe-wide bins in the analysis band, so it is coarse for excerpts under 2 s.

#### S13. Phase grid of the exported cycles
- Functions: `modulation_shape_waveforms_to_dataframe`, `plot_modulation_shape_panel`, `compute_sine_template_fit`.
- Wrong: cycles sampled at phases j/100 were exported and plotted at j/99.
- Changed: one grid j/n everywhere (`_cycle_phase_axis`); phase 0 = crest of the fundamental.
- Before -> after: last `normalized_phase` 1.00 -> 0.99.

#### S14. Different column names for "not run" rows
- Function: `modulation_shape_result_to_dict`, new `modulation_shape_empty_dict`.
- Wrong: the GUI placeholder used three names that a real run never wrote (`ModShape_DominantBinPowerFraction`, `ModShape_PositiveNegativeAsymmetry_%`, `ModShape_WaveformSimilarity`).
- Changed: the module also writes these three names, and `modulation_shape_empty_dict()` returns a NaN row with exactly the keys of a real run (GUI change required to use it).

#### S15. Figure `plot_modulation_shape_panel`
- File name: base name only, above the cards (it sat on the card border).
- Spectrum: dB relative to the dominant peak (-60 to 0 dB) instead of the per-bin fraction (peak 0.05); harmonics of the dominant marked; "Second component" line only when one exists.
- Rolling panel: title states the window in seconds and in vibrato periods; y axis "Dimensionless, 0 to 1"; explicit legend.
- Cycle panel: cycles relative to their mean in a visible colour, number of cycles in the title, mean cycle (harmonic model) and fundamental-only sinusoid drawn; x axis "Cycle phase (fraction of period; 0 = crest of the fundamental)"; y axis "De-drifted F0 (cents re. cycle mean)".
- Text card: wrapped inside the card; signed asymmetries with their sign convention; harmonic ratios, distortion and noise floor; first note of the analysis.
- The PNG is saved at the fixed figure size (no `bbox_inches="tight"`).

#### S16. Complexity panel (`vibrato_complexity.py`; the module is not called by the program)
- `_set_data_limits` (new), panels A and B: the background image forced both axes to start at 0. Data spanning 5.27-5.63 Hz used 6 % of the x axis -> 77 %.
- `_panel_stability_decomposition` (fallback): missing terms are left out and the weights renormalized as in `vibrato_dynamics._compute_stability_index`. CV-extent missing: segments 30.0 + 20.0 = 50.0 beside an index of 76.9 -> 46.2 + 30.8 = 76.9.
- `_panel_radar`: a missing value was drawn at radius 0; the outline is now interrupted, a cross marks the axis and the area is filled only when all values exist.
- `_panel_phase_waterfall`: captions say that the upper bar is the share by phase type and the lower bar the chronological timeline.
- Not changed: text overflow of panel F, overlap of the radar title with panel A, the narrow third column, and phases whose name is not in `_PHASE_ORDER` (for example `not_analyzed`) are missing from the upper bar.


## Part 5. Source-filter AM/FM and Research Profile

Files changed: `vibrato_source_filter_amfm.py`, `research_profile.py`, `vibrato_advanced_options.py`.
New test file: `tests/audit_2_2_amfm_profile.py` (20 checks, all pass; `tests/validation_audit_2_1.py` 22/22 and `tests/validation_suite.py` 8/8 still pass, unedited).

Test signals: 44.1 kHz, 3 s, 20 harmonics, F0 220 or 440 Hz, FM 5.5 Hz, +-50 cents; GUI options (window 46 ms, step 5 ms, band 2-15 Hz, order 4). Before = 2.1.1, after = 2.2.0. Before/after figures and raw outputs are in `audit/agent5/fix/`.

### A. Source-filter AM/FM (`vibrato_source_filter_amfm.py`)

#### A1. F0 and audio on different time origins — `analyze_source_filter_amfm`, `analyze_source_filter_amfm_from_dynamics`
- Wrong: the module assumed that F0 time 0 is the first audio sample; the GUI re-zeroes F0 at the first voiced frame.
- Changed: new argument `time_offset_s` (and option `f0_time_offset_s`), the audio time of F0 time 0; default 0. `times_s` is returned on the F0 axis. A note is added when the audio covers less than 90 % of the F0 contour. Level frames within 50 ms of the ends of the F0 contour are dropped before filtering (`raw_edge_exclude_s`), so an abrupt onset does not ring through the band-pass. The GUI must pass the offset (see the GUI section at the end).
- Numbers (true in-phase 20 % AM, Praat F0, real GUI helpers): no leading silence r 0.49, lag +29.9 ms -> r 0.999, lag 0.0 ms; 0.25 s silence r -0.02, lag +49.9 ms, SD 7.0 dB -> r 0.998, lag -0.1 ms, SD 1.23 dB (truth 1.23).

#### A2. FM alone reported as AM — `_track_harmonic_amplitudes` (new `_track_harmonic_amplitudes_demod`)
- Wrong: with a fixed 46 ms window the sweeping upper harmonics are smeared and their level drops twice per vibrato cycle.
- Changed: each harmonic is demodulated with the phase of h x F0(t) before windowing (frequency-following), decimated with a -120 dB anti-alias filter, and read at the interpolated peak within +-25 % F0. Window = min(`window_ms`, `window_periods` = 6 periods of the median F0) (27 ms at 220 Hz, 14 ms at 440 Hz). A harmonic is tracked only if its whole excursion is below `max_frequency_hz`. The 2.1.x tracker remains available as `tracking_method="stft_peak"`.
- Numbers (no AM, flat spectrum; truth 0): observed AM SD 0.227 -> 0.002 dB at 220 Hz, 0.633 -> 0.001 dB at 440 Hz; H11 at 440 Hz 1.44 -> < 0.01 dB; label at 440 Hz `mostly_residual_or_unexplained_am` -> `low_am_or_undetermined`.
- Meaning: `SFAMFM_ValidHarmonics` can be one lower than before (440 Hz: 11 -> 10). New `SFAMFM_AnalysisWindow_ms`.

#### A3. AM at twice the vibrato rate reported as uncoupled — `_order_components`, `_phase_locking_value(order=2)`
- Changed: the observed AM is projected on the FM phase at 1x and 2x. New outputs: `SFAMFM_Observed_AM_1x/2x_Amplitude_dB`, `..._VarianceFraction`, `SFAMFM_Observed_FM_AM_PhaseLag_deg` (1x, positive = AM after FM, [-180, 180]), `SFAMFM_Observed_AM_2x_Phase_deg`, `SFAMFM_Observed_FM_AM_PLV_2x` (+ `_p`), `SFAMFM_Observed_AM_DominantRate_Hz`, `SFAMFM_CouplingOrder` (`1x_vibrato_rate` | `2x_vibrato_rate` | `none_detected` | `not_available`), `SFAMFM_CouplingSignificant`.
- Numbers (20 % AM at 11 Hz): r 0.02, PLV 0.025, "no coupling" -> order `2x_vibrato_rate`, 2x variance share 0.97, PLV 2x 0.986 (p 1e-6), dominant AM rate 11.0 Hz. AM SD 1.110 -> 1.139 dB at 220 Hz and 1.282 -> 1.195 at 440 Hz (truth 1.25 / 1.22).

#### A4, A5, A10. Filter prediction — `_predict_f0_locked_harmonic_am` (replaces `_predict_filter_am_from_harmonics`)
- Wrong: the slope was a central difference between the mean levels of neighbouring harmonics. It contained the source tilt, was near zero for the harmonic nearest a resonance, and the top harmonic got no prediction.
- Changed: for each harmonic the band-passed level is regressed on its own F0 deviation, level_h ~ b_h x + c_h (x^2 - mean x^2): slope and curvature of the envelope along the actual excursion. Level differences between harmonics are not used. Not attributed to the envelope: a curvature common to all harmonics, and a common slope steeper than 18 dB/octave (`max_common_slope_db_per_octave`). AM that lags F0 is not fitted.
- Numbers: 1/h source without filter (truth 0): predicted SD 0.184 / 0.201 dB -> 0.000. Resonator 700 Hz, F0 220: H3 true SD 1.34, predicted 0.00 -> 1.29; H2 true 0.23, predicted 0.31 -> 0.22; H4 true 0.93, predicted 0.80 -> 0.91. Resonator on H3 (660 Hz): H3 true 0.33 at 11 Hz, predicted 0.09 -> 0.26 with dominant order 2. Harmonics without prediction: [12] -> none.
- Meaning: `predicted_filter_am_db` and `residual_am_db` now exist only in the band-passed domain (the two "raw" and "component" predicted columns are identical). `SFAMFM_Predicted_FM_AM_r / _PLV` keep their keys but remain trivially near +-1 for a 1x prediction; do not interpret them.

#### A6. `SFAMFM_PredictedFractionOfObservedVariance`
- Wrong: predSD^2 / obsSD^2 clipped to [0, 5].
- Changed: 1 - var(residual)/var(observed) of the harmonic-mean series, clipped to [0, 1] (negative -> 0). New `SFAMFM_HarmonicLevelExplainedFraction` (pooled over harmonics; this one drives the label) and `SFAMFM_HarmonicLevel_RMS_SD_dB`.
- Numbers: resonator only 1.06 -> 1.00 (pooled 0.99); tilted source, no AM 0.66 -> not defined as AM is absent (predicted SD 0); uniform AM 0.00-0.02 -> 0.00.

#### A7. Mechanism label — `analyze_source_filter_amfm`
- Wrong: rules on a ratio of SDs computed on unfiltered tracks; filter-only signals never got the filter class; a crescendo changed the label.
- Changed (label strings unchanged): `low_am_or_undetermined` if the RMS over harmonics of the band-passed level SD < 0.25 dB; `mostly_filter_predicted_am` if the pooled explained fraction >= 0.60; `mixed_filter_and_residual_am` if >= 0.25; else `mostly_residual_or_unexplained_am`; `undetermined` (basis `common_in_phase_slope_ambiguous`) when >= 80 % of the prediction is one slope shared by all harmonics. `SFAMFM_CommonModeAM_SD_dB`, `SFAMFM_HarmonicSpecificAM_SD_dB`, `SFAMFM_HarmonicSpecificFraction` are now computed on band-passed, edge-trimmed tracks. New `SFAMFM_InterpretationText` with descriptive wording; `SFAMFM_ClassificationBasis` has new values.
- Numbers: five resonator-only signals: mixed x4 + mostly_residual x1 -> `mostly_filter_predicted_am` x5. Crescendo 0 / 6 / 12 dB: common-mode SD 0.607 / 1.814 / 3.473 and labels mixed / mixed / mostly_residual -> 0.453 / 0.453 / 0.453 and the same label three times. Uniform 20 % AM (any lag): `mostly_residual_or_unexplained_am` (unchanged).
- Limit that remains: a small level change common to all harmonics and exactly in phase with F0 (below 18 dB/octave equivalent, e.g. 5 % AM with 50 cents) cannot be told from an envelope tilt; it is labelled `undetermined`, not attributed.

#### A8. r on the scatter panel — `plot_source_filter_amfm_panel`
- Changed: the panel prints `observed_predicted_r` (new key `SFAMFM_ObservedPredicted_r`) and the explained variance. Before: "r = -1.000" on clouds whose correlation was 0.02 / 0.33; after: 0.004 and 0.998 (case 1 has no predicted AM; case 2 is filter-only).

#### A9. Significance and reliability — `_plv_p_value`, `_r_p_value`
- Changed: p(PLV) = exp(-N PLV^2) with N = vibrato cycles after trimming; p(r) from a t test with 2N - 2 degrees of freedom. New keys `SFAMFM_Observed_FM_AM_r_p`, `..._PLV_p`, `SFAMFM_Residual_..._p`, `SFAMFM_VibratoCycles`, `SFAMFM_FM_Rate_Hz`. `SFAMFM_ReliabilityLabel`: `low` below 3 cycles or below the harmonic minimum, `moderate` below 8 cycles, else `experimental_good`.
- Numbers: independent 2-15 Hz noise, 500 trials: false positives at p < 0.05: PLV 0.0 %, r 0.0-0.2 % (the test is conservative). 0.4 s excerpt: `experimental_good` -> `low`; 1 s: `moderate`. True coupling, 3 s: p < 0.001.
- Limit: an unrelated oscillation within about 1/duration of the vibrato rate stays phase-locked over the excerpt and passes any such test.

#### A11. Edge trimming, single band-pass, lag interpolation — `_edge_keep_mask`, `am_lag_after_fm_s`
- Changed: the FM component is computed from F0 (cents re. median) and band-passed once (2.1.x filtered the dynamics component a second time: first peak 20 cents for a true 50). SD, r, PLV, lag and the regression use frames more than `edge_trim_s` = 0.20 s (at most 15 % of the excerpt) from each end; new series column `used_for_summary`. The cross-correlation is normalised per lag and its maximum is interpolated with a parabola; constant input returns NaN.
- Numbers: lag at 45 degrees 24.9 -> 22.3 ms (truth 22.7); 10-170 degrees: error <= 2.2 ms -> <= 0.4 ms; in-phase r 0.989 -> 0.999. `am_lag_after_fm_s` is also used by `vibrato_dynamics.py`; its regression checks still pass.

#### A12. Figure — `plot_source_filter_amfm_panel`
FM (cents) and AM (dB) on separate axes with the excluded edges shaded; scatter with equal scales, y = x line, the real r and the explained variance; all tracked harmonics drawn with a colour bar (was the first 8, undeclared); text panel in plain wording with lag, phase, coupling order, p-values, cycles and window; one caution line; no "2.0" in the title; the file-name line has its own space above the panel titles (third pass).

### B. Research Profile (`research_profile.py`)

#### B1. Irregular vibrato labelled steady; "fragmented" rarer with more irregularity — `_assign_Profile`, `_classify_trend_label`, `_build_trend_descriptor`, `_roughness_percent`, `_full_cycle_series`
- Wrong: PlateauScore and the core median were computed inside the steady run; variability was tested after the shapes.
- Changed: (1) cycle-to-cycle variation = 100 SD(successive differences)/sqrt(2)/mean of the full-cycle extent and rate; `fragmented_multiphase` when it is >= 15 % (extent) or >= 8 % (rate), tested before any shape. (2) The reference level is the median of the central 40 % of the trimmed series; `PlateauScore` is the share of the whole trimmed span within tolerance of it. (3) Shapes use the signed early and late changes relative to the centre. (4) The HoE trend uses the mean of adjacent half-cycles, so a glide does not break the plateau. `steady_run` is no longer used by `_build_trend_descriptor`; the rHE summary is used for an agreement check and the rate summary for the text.
- Numbers (flat envelope, 80 contours per level; `fragmented_multiphase` / `steady_plateau_excerpt`): measured CV 13 / 8 %: 36 / 41 -> 18 / 19 (37 `uncertain_Profile`); 23 / 12 %: 20 / 34 -> 79 / 0; 32 / 16 %: 10 / 26 -> 80 / 0. Extent 10 -> 75 -> 13 cents, irregular: "steady plateau" -> `uncertain_Profile` (plateau score 1.00 -> 0.38). Extent oscillating 100-20-100-20-100 %: `rise_plateau_fall` -> `fragmented_multiphase`.
- Meaning: `Research_HoE_PlateauScore` (whole span), `OnsetStrength`, `ReleaseStrength`, `CoreMedian` refer to the central 40 %; `VariabilityPercent` is the cycle-to-cycle variation. New keys `Research_ExtentCycleToCycleVariation_%`, `Research_RateCycleToCycleVariation_%`, `Research_HoE_EarlyChange`, `Research_HoE_LateChange`; trend table columns `EarlyChange`, `LateChange`, `PlateauScoreCentral`. QC flag `fragmented_behavior` now needs two steady runs of at least the minimum length and no longer drives the label.

#### B2. `uncertain_short_excerpt` unreachable — `analyze_research_profile`, `_short_excerpt_result`, `TooFewCyclesError`
- Changed: too few extrema or half-cycles no longer raises; the result has the label `uncertain_short_excerpt`, the QC flag `too_few_cycles`, empty series and NaN values, and the figure says so. The same label is given below `min_full_cycles_for_profile` = 5 full cycles (values are still computed).
- Numbers: 0.3-0.55 s: ValueError -> `uncertain_short_excerpt`; 0.65-0.9 s (3-4.5 cycles): `steady_plateau_excerpt` without flag -> `uncertain_short_excerpt` + `too_few_cycles`; grid of 7680 contours: 0 -> 1735 times, 130 exceptions -> 0.

#### B3. Labels near thresholds — `_assign_Profile`
- Changed: monotonic trends use a relative total change (`monotonic_min_relative_change` = 0.20 of the central level, with |rho| >= 0.60) instead of 6 cents/s (`strong_slope_*` are kept but unused). QC flag `borderline_label` and `Research_ProfileConfidence` (`clear` | `borderline` | `not_available`) when a deciding value is within 20 % of its threshold or the HoE and rHE trends disagree.
- Numbers (same contour + 2-cent noise, 40 seeds): ramp 35 -> 65 cents: 19 `uncertain_Profile` / 21 `monotonic_increase` -> 40 / 0 `monotonic_increase`; moderately irregular contour: 16 / 24 -> 37 `uncertain_Profile` / 3 `monotonic_increase`, all flagged borderline. Ramp 40 -> 60 cents (rho 1.00): `uncertain_Profile` -> `monotonic_increase`, for 25, 50 and 100 cents alike.

#### B4. `Research_FullCVHoE_%` inflated by glide; B5. `Research_FullCVRate_%`
- Changed: all CVs (full, steady, phases) are taken over non-overlapping full cycles: extent = mean of a rising and a falling half-cycle, rate = 1 / (sum of the two half-cycle durations). New key `Research_CV_Basis`.
- Numbers, HoE CV of a perfectly regular vibrato with a glide of 100 / 200 / 400 cents/s: 9.2 / 18.5 / 37.1 % -> 0.1 / 0.1 / 0.2 %.
- Numbers, rate CV against the CV of the true peak-to-peak rates (imposed 5 / 10 %): ratio 0.95 / 0.94 -> 1.03 / 1.01. Correction to the audit report: the 25 % underestimation stated there used the imposed per-cycle CV as truth, which is not what any extremum-based period measures; against the correct truth the 2.1.1 value was 1-6 % low.

#### B6. "Cycles" are full cycles
- Changed: `NumCycles` (phases), `Research_OnsetTransitionCycles` and the figure count full cycles; `NumHalfCycles`, `Research_OnsetTransitionHalfCycles`, `HalfCycleIndex`, `HalfCycleCenterTime_s`, `Research_NFullCycles` added. Option names ending in `_cycles` still count half-cycles (documented in the module header).
- Numbers: 3 s at 5.5 Hz: "steady core: 32 cycles" -> "16.0 cycles".

#### B7. Missing values
- Changed: a steady run shorter than `steady_min_cycles` is not accepted (was: longest run of any length); steady values are then NaN and the flag `no_steady_core` is set.

#### B8. Wording and figure — `PROFILE_LABEL_TEXT`, `plot_research_profile_panel`, `_plot_trend`
- Label strings are unchanged. New `Research_ProfileText` and reasoning texts describe the contour ("irregular (high cycle-to-cycle variability)", "extent rises, then holds", "no single pattern", "local middle line") instead of "fragmented or multi-phase vibrato sample", "behaves like", "intended middle line".
- Figure: title without version; file name on its own line; high-contrast lines; panel C with a fixed lower bound, the three steadiness limits drawn and named in the legend; steady stretches shaded visibly and single half-cycles included; onset and release lines in the legend; note boxes removed from the data area (one footer line); legends below the axes; plateau tolerance band and central median in the trend panels; filter edge zone shaded; table and text >= 8 pt; signed "steady core minus full note"; the plot uses the options of the analysis (`options_used`).

#### B9. Straight tone before or after the vibrato (third pass) — `_prepare_cycle_domain_series`, `plot_research_profile_panel`
- Wrong: the peak and trough envelopes were extrapolated (cubic) beyond the first and last extremum. With 1 s of straight tone before a perfect 5.5 Hz / 50 cent vibrato the middle line diverged (contour "re. middle line" thousands of cents away at t = 0, `reference_pitch_hz` 41 Hz instead of 220 Hz), which flattened the figure and, through the smoothing of the middle line, biased the rHE of the first half-cycles. In addition the band-pass pre-ringing produced an extremum on the straight tone, giving a first half-cycle of half the true extent. This was not only a drawing problem.
- Changed: (1) envelopes are held at their end values outside their extrema (no extrapolation); (2) before the first and after the last extremum the middle line is the rolling median of the contour (window `reference_window_s`), cross-faded over 0.1 s; (3) an extremum at either end whose swing to its neighbour is below `edge_extremum_min_swing_ratio` = 0.6 of the next swing (unfiltered values) is discarded; (4) the y axis of the contour panel follows the vibrato (1.3 x the largest excursion between the first and last extremum, at most about 4 x), with a note when the contour continues beyond it.
- Numbers (ideal contour, 1 s straight + 3 s vibrato; truth 50 cents, 220 Hz): contour re. middle line at t = 0: 2908 -> 0.0 cents; reference pitch at t = 0: 41.0 -> 220.0 Hz; first half-cycle HoE 24.96 -> 49.95; first two rHE 32.4, 45.1 -> 49.96, 49.98; mean HoE 49.23 -> 49.99; mean rHE 49.32 -> 49.98; QC `cropped_left_possible` -> none. A vibrato that starts at t = 0 keeps all its half-cycles (43 in 4 s) and its values are unchanged.
- Meaning: `reference_pitch_hz`, `centered_cents` and the rHE of the first and last half-cycles change for notes with a straight part; the first or last half-cycle can disappear when it was a filter artefact. Regression test `test_straight_tone_before_vibrato`.

### C. `vibrato_advanced_options.py`
New default `source_filter_amfm_window_periods` = 6.0; help texts for the module, the window and the low cut describe the 2.2.0 definitions. No numerical content.

### D. Change needed in `gui_pyside6_fixed.py` (not edited by this agent)
See the hand-back message: pass `time_offset_s` to `analyze_source_filter_amfm_from_dynamics`.


## Part 6. Experimental: cycle-to-cycle periodicity

**Status: experimental.** This output was added in 2.2.0 next to the existing regularity values. It does not replace or change any of them (checked: with the module switched off, all 470 other summary values of four test files are identical). **It has not been validated against listener judgements.** The numbers below show that it measures what it is defined to measure on synthetic signals; they do not show that it matches perceived regularity.

Module: `vibrato_periodicity.py` (numpy and scipy only). Tests: `tests/audit_2_2_periodicity.py`. Definitions version written to the outputs: `experimental-2.2.0`.

#### Definition

The idea is the one behind the harmonics-to-noise ratio of glottal cycles: a vibrato is regular when each cycle repeats the cycle before it.

1. The F0 track is converted to cents. Unvoiced frames (NaN, or missing frames) split the track into runs when the gap is longer than 0.08 s; shorter gaps are interpolated. Each run is analysed on its own. Contours sampled below 200 Hz are brought to 200 Hz with a cubic spline.
2. Vibrato rate: peak of the power spectrum of the runs between 2.5 and 10 Hz (after a 2-12 Hz band-pass), then replaced by the median rate of the accepted cycles and the segmentation repeated once. No peak inside the band means no vibrato.
3. x(t) = contour band-passed between 0.4 and 4 times the vibrato rate (zero phase). This keeps harmonics 1 to 3 of the vibrato waveform and removes pitch drift.
4. Cycle boundaries b_k = upward zero crossings of the contour band-passed between 0.5 and 1.5 times the vibrato rate. Cycle k is [b_k, b_k+1), duration T_k. Boundaries closer than half a period to a run end are not used.
5. A cycle is accepted as vibrato when (a) its duration is between 0.5 and 2 times the vibrato period, (b) its half-extent (half peak-to-peak of x in the cycle) is at least 10 cents and at least 0.20 of the median half-extent of the cycles above 10 cents (the convention of the dynamics module), and (c) the envelope of the fundamental band does not fall below half of that threshold anywhere in the cycle (vibrato present throughout the cycle).
6. For each pair of consecutive accepted cycles (k, k+1) of the same run:

       a = x on [b_k,   b_k   + T_k)     cycle k
       b = x on [b_k+1, b_k+1 + T_k)     the stretch of the same length that follows it
       S_raw   = 2<a,b> / (|a|^2 + |b|^2)

       c_k, c_k+1 = cycles k and k+1, each sampled over its own duration (time-normalised)
       S_warp  = 2<c_k,c_k+1> / (|c_k|^2 + |c_k+1|^2)
       S_shape = <c_k,c_k+1> / (|c_k| |c_k+1|)

   Every segment is sampled at 32 points and has its own mean removed. The lag of the un-warped comparison is local (T_k, the duration of the first cycle of the pair), not the global period.
7. Results:

       S                = mean over pairs of S_raw                 (-1 to 1)
       Index            = 100 * max(S, 0)
       loss_rate        = mean(S_warp - S_raw)     disappears when the two cycles are time-normalised
       loss_extent      = mean(S_shape - S_warp)   disappears when their amplitudes are equalised
       loss_shape_noise = mean(1 - S_shape)        what remains: change of shape, and F0 noise
       1 - S = loss_rate + loss_extent + loss_shape_noise          (exact, no weights)

   A loss can be slightly negative (order 0.001) through estimation noise; the sum is still exact.
8. Reported apart, not in the index: rate trend and half-extent trend (slope of a straight line through the cycle values, in % of the mean per second), coverage (duration of the accepted cycles divided by the analysable span, which runs from the first to the last usable boundary of each run), number of vibrato runs (groups of consecutive accepted cycles), number of cycles and of pairs.
9. No number is given, only a status text, when: no spectral peak; no cycle reaches 10 cents; the oscillation is noise-like (less than half of the power of x lies in the fundamental band); fewer than 3 pairs.
10. Several selected regions: each region is analysed alone and S and the losses are averaged with the number of pairs as weight (the mean over all pairs). Cycles are never paired across regions, across unvoiced gaps or across an interruption of the vibrato.

#### What it does not depend on (measured, synthetic contours)

| Factor varied | Result |
|---|---|
| Periodic sinusoid, rate 4.5 / 5.5 / 6.5 / 7.5 Hz x half-extent 20 / 50 / 150 cents x duration 1.5 / 3 / 6 s x contour rate 50 / 100 / 200 Hz (108 cases) | Index 99.96 to 100.00 |
| Rate 3 to 9 Hz x contour rate 50 / 100 / 200 Hz x three starting phases (72 cases) | Index 99.81 to 100.00; rate found within 1 % |
| Periodic non-sinusoidal cycle, second harmonic 0.1 / 0.2 / 0.4 | 100.00 / 99.99 / 99.97 |
| Double-peaked cycle (third harmonic 0.5); second harmonic 0.9 | above 99.5; above 99.0; one cycle per period in both |
| Mean F0 110 / 220 / 660 Hz, input in Hz against the same contour in cents | difference below 0.05 |
| Pitch drift of 50 cents/s under the vibrato | difference below 0.3 |
| Slow rate drift 5 -> 5.5 / 6 / 7 Hz in 4 s | 99.98 / 99.95 / 99.81 (rate trend +2.3 / +4.4 / +8.3 %/s) |
| Half-extent ramp 50 -> 30, 50 -> 10, 10 -> 50, 30 -> 50 cents in 4 s | 99.97 / 99.75 / 99.70 / 99.97 (half-extent trend -12 / -32 / +34 / +13 %/s) |
| Audio (WAV -> Praat -> program) against the true trajectory, 68 files | mean absolute difference of the index 0.40; below 0.15 in every condition without added F0 noise |

#### What it responds to (mean of 5 seeds, true trajectories, 4 s, 5.5 Hz, 50 cents)

| Irregularity (independent from cycle to cycle) | Index | Share of the loss in the expected term |
|---|---|---|
| Period jitter 2 / 5 / 10 / 20 % | 99.7 / 98.0 / 92.2 / 76.8 | rate: 88 / 90 / 90 / 88 % |
| Half-extent variability 10 / 20 / 40 % | 99.6 / 98.6 / 94.2 | extent: 88 / 88 / 85 % |
| F0 noise 5 / 10 / 20 cents (band-limited to 25 Hz) | 98.8 / 95.2 / 82.8 | shape + noise: 69 / 69 / 71 % |

#### Grid of 69 synthetic files: true trajectory against audio

Truth = the generated cents trajectory analysed directly (200 Hz). Audio = the WAV file analysed by the program in Research Mode with Praat (contour at 100 Hz). Conditions with three seeds are means. Losses are in points (100 x loss).

| Condition | Index truth | Index audio | Rate loss truth | Rate loss audio | Extent loss truth | Extent loss audio | Shape+noise loss truth | Shape+noise loss audio | Pairs | Coverage truth / audio |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| ratejit02 | 99.70 | 99.69 | 0.27 | 0.26 | 0.00 | 0.00 | 0.04 | 0.05 | 19 | 1.00 / 1.00 |
| ratejit05 | 98.12 | 98.14 | 1.68 | 1.67 | 0.00 | 0.00 | 0.19 | 0.19 | 19 | 1.00 / 1.00 |
| ratejit10 | 92.82 | 92.85 | 6.38 | 6.33 | 0.01 | 0.01 | 0.79 | 0.81 | 19 | 1.00 / 1.00 |
| ratejit20 | 78.06 | 78.19 | 19.03 | 18.91 | 0.05 | 0.06 | 2.86 | 2.85 | 19 | 1.00 / 1.00 |
| extjit05 | 99.92 | 99.90 | -0.00 | 0.00 | 0.07 | 0.07 | 0.01 | 0.03 | 19 | 1.00 / 1.00 |
| extjit10 | 99.67 | 99.66 | -0.00 | -0.00 | 0.30 | 0.30 | 0.04 | 0.05 | 19 | 1.00 / 1.00 |
| extjit20 | 98.64 | 98.64 | 0.00 | -0.01 | 1.21 | 1.21 | 0.15 | 0.16 | 19 | 1.00 / 1.00 |
| extjit40 | 94.42 | 94.45 | -0.00 | -0.01 | 4.75 | 4.75 | 0.83 | 0.81 | 19 | 1.00 / 1.00 |
| noise02 | 99.81 | 99.84 | 0.03 | 0.04 | 0.04 | 0.01 | 0.13 | 0.11 | 19 | 1.00 / 1.00 |
| noise05 | 98.82 | 99.19 | 0.18 | 0.15 | 0.22 | 0.07 | 0.79 | 0.59 | 19 | 1.00 / 1.00 |
| noise10 | 95.55 | 97.01 | 0.71 | 0.46 | 0.75 | 0.29 | 2.99 | 2.24 | 19 | 1.00 / 1.00 |
| noise20 | 84.73 | 89.87 | 2.73 | 1.27 | 2.07 | 1.00 | 10.46 | 7.86 | 19 | 1.00 / 1.00 |
| ratedrift_5to5.5 | 99.98 | 99.96 | -0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.04 | 18 | 1.00 / 1.00 |
| ratedrift_5to6.0 | 99.95 | 99.92 | 0.02 | 0.03 | 0.00 | 0.01 | 0.03 | 0.04 | 19 | 1.00 / 1.00 |
| ratedrift_5to7.0 | 99.83 | 99.78 | 0.14 | 0.18 | 0.01 | 0.01 | 0.03 | 0.03 | 21 | 1.00 / 1.00 |
| extramp_50to50 | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| extramp_50to30 | 99.97 | 99.95 | -0.00 | 0.01 | 0.03 | 0.03 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| extramp_50to10 | 99.75 | 99.73 | -0.00 | 0.01 | 0.25 | 0.25 | 0.00 | 0.01 | 19 | 1.00 / 1.00 |
| extramp_10to50 | 99.70 | 99.68 | -0.00 | 0.00 | 0.30 | 0.30 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| extramp_30to50 | 99.97 | 99.95 | -0.00 | 0.00 | 0.03 | 0.03 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| h2_10 | 100.00 | 99.97 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| h2_20 | 99.99 | 99.96 | 0.01 | 0.03 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| h2_40 | 99.97 | 99.92 | 0.02 | 0.07 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| rate4.5 | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 15 | 1.00 / 1.00 |
| rate6.5 | 100.00 | 99.97 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 23 | 1.00 / 1.00 |
| rate7.5 | 100.00 | 99.97 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 27 | 1.00 / 1.00 |
| ext20 | 100.00 | 99.97 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| ext100 | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| ext150 | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| dur1.5 | 99.96 | 99.88 | -0.04 | 0.01 | 0.00 | 0.00 | 0.07 | 0.11 | 5 | 1.00 / 1.00 |
| dur2.5 | 99.99 | 99.95 | -0.09 | -0.04 | 0.01 | 0.01 | 0.09 | 0.08 | 11 | 1.00 / 1.00 |
| dur6.0 | 100.00 | 99.98 | -0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 30 | 1.00 / 1.00 |
| f0_440 | 100.00 | 99.99 | -0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 19 | 1.00 / 1.00 |
| f0_660 | 100.00 | 99.89 | -0.00 | 0.07 | 0.00 | 0.00 | 0.00 | 0.03 | 19 | 1.00 / 1.00 |
| onset1s | 99.14 | 99.14 | 0.00 | -0.01 | 0.75 | 0.76 | 0.10 | 0.12 | 14 | 0.81 / 0.74 |
| onset2s | 99.81 | 99.81 | 0.00 | -0.02 | 0.12 | 0.12 | 0.06 | 0.09 | 8 | 0.45 / 0.44 |
| frag1 | 99.98 | 99.97 | 0.01 | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 | 14 | 0.80 / 0.80 |
| frag2 | 98.44 | 98.57 | 0.04 | 0.03 | 0.83 | 0.75 | 0.69 | 0.65 | 11 | 0.70 / 0.70 |
| straight | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 0.00 / n/a |
| am20_inphase | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| am20_lag90 | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |
| am20_anti | 100.00 | 99.98 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 19 | 1.00 / 1.00 |

The straight tone has no audio value because the program stops that file before the research block ("No valid vibrato cycles were found"), as it did before; on the true trajectory the module returns NaN with the status "no_vibrato_detected: half-extent below 10 cents".

#### Known limits

- **Not validated against listener judgements.** No claim is made about perceived regularity, and no label (regular / irregular) is attached to the index.
- **Low sensitivity to extent variability, by construction.** The similarity of two cycles of the same shape whose sizes differ by a ratio r is 2r/(1+r^2): a 40 % cycle-to-cycle variability of the half-extent costs about 5 points (measured 94.2 to 94.4), 20 % about 1.4 points. The index is mostly an index of timing and shape; extent variability has to be read from the extent loss or from the existing variability values.
- **F0 noise depends on the pitch tracker.** With 10 and 20 cents of added F0 noise the audio index is higher than the truth index (97.0 against 95.6; 89.9 against 84.7) because the Praat analysis smooths the noise before the module sees it. This is the only condition where audio and truth differ by more than 0.15 points.
- **Noise is not assigned cleanly.** About 70 % of the loss caused by F0 noise goes to shape + noise; the rest appears as rate loss and extent loss, because noise also moves the zero crossings and the cycle sizes. Similarly about 10 % of the loss of pure period jitter appears as shape + noise.
- **Cycle-based jitter and shimmer are not reported from these cycles.** They were tested and are biased: the period jitter is underestimated by about 37 % (3.5 % measured for 5.8 % true) because the boundaries come from a band-passed signal, and 20 cents of F0 noise alone produces 18 % of apparent extent shimmer and 4 % of apparent jitter. The program's existing cycle jitter is unchanged.
- **Short excerpts.** At least 3 pairs are needed, and half a period is discarded at each run end: about 1 s of vibrato at 5.5 Hz is the minimum. With few pairs the value is noisy (1.5 s gives 5 pairs).
- **Transitions.** The first and last cycle of a vibrato run (onset, release, edges of an interruption) are real changes of extent and shape and are counted when they pass the presence rule: an onset of 0.3 s costs up to 0.9 points in a 4-s excerpt (onset1s 99.1), two interruptions cost 1.4 points (frag2 98.6).
- **Noise-like oscillation.** F0 noise without vibrato was rejected in all 120 noise-only trials with the final threshold (largest fundamental-band share 0.48, threshold 0.50). A weak vibrato buried in stronger noise (half-extent 15 cents with 20 cents of noise) can be rejected by the same rule; the status text says so.
- **Vibrato rate range.** Checked for 3 to 9 Hz and contour rates of 50 to 200 Hz. Outside the 2.5-10 Hz search band no value is given.
- **Trends** are straight-line fits over the accepted cycles; on short or interrupted excerpts they are rough (dur1.5: +2 to +3 %/s for a constant rate).
