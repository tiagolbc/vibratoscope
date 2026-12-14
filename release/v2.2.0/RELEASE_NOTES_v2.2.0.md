# VibratoScope 2.2.0

Author: Tiago Lima Bicalho Cruz

VibratoScope 2.2.0 corrects the modules that describe vibrato beyond rate and half-extent: cycle variability, nonlinear regularity, Core FM, dynamic analysis, modulation shape, source-filter AM/FM and the Research Profile. The corrections follow an audit of version 2.1.1 in which a defect was counted only when the function of 2.1.1, called with a synthetic signal of known truth, returned the wrong number. The full list, with values before and after, is in `CORRECTIONS_2_2_0.md`.

The corrections were made in place. Names of exported values are kept; several values change, and results of 2.2.0 are not comparable with 2.1.1 for the values listed below.

## Main corrections

- **F0 and audio time origin.** The F0 track and the audio now share one time origin. A 20 % amplitude modulation imposed in phase with the vibrato gave r = 0.49 to 0.80 in 2.1.1 and gives r = 0.99 now.
- **Cycle timing.** Extrema are located on the band-passed contour, timed on the contour low-passed at 20 Hz and read on the unfiltered contour. A true period jitter of 4.1 % is recovered as 3.7 to 3.8 % at 5.5 to 7.5 Hz (2.1.1: 3.3 to 2.1 %). A perfect sinusoid has 0.02 % jitter at any duration (2.1.1: 0.82 % at 1.5 s).
- **Asymmetric and double-peaked vibrato.** Jitter measures use complete cycles. A periodic triangle with a 30 % rise had a local jitter of 69 %; it now has 0.09 %. The outlier filter no longer removes deep troughs that repeat in every cycle.
- **Nonlinear regularity.** Sample Entropy, DET and line length are computed on a detrended series with 16 points per vibrato period, where vibrato is present. They no longer depend on the vibrato rate, the contour sampling rate or the note duration. `Regularity_L` is in vibrato periods.
- **Core FM.** A perfect sinusoid scores 99.7 to 99.9 at any duration, rate, extent or start phase (2.1.1: 87.8 at 1 s, 98.6 at 12 s). The index is not reported when there is no vibrato or when a component is missing. Each selected region is scored on its own. Variability is measured about a slow trend, so a gradual change of extent or rate is not counted as irregularity. Excursion balance and AM/FM phase locking are descriptors and are in no index. `corefm_definition = "2.0.3"` or `"2.0.3+period_sync"` reproduces the earlier definitions.
- **Dynamics.** Onset after a straight tone is detected (2.1.1: 0 of 11 cases; now 11 of 11). The fragmentation index measures interruptions only. Release time, drift, dynamic range, initial phase and phase slips follow corrected definitions.
- **Modulation shape.** A 20 % second harmonic is measured as a power ratio of 0.040 at any vibrato rate from 4.5 to 8 Hz (2.1.1: 0.033 at 5.5 Hz, 0.006 at 7.4 Hz). Asymmetries are signed. Noise is no longer labelled as a shape.
- **Source-filter AM/FM.** Harmonics are demodulated along h x F0, so frequency modulation alone no longer appears as amplitude modulation. Coupling is evaluated at once and at twice the vibrato rate. The explained variance is a variance fraction.
- **Research Profile.** Cycle-to-cycle variability is tested before envelope shape, so an irregular vibrato is no longer labelled "steady plateau". Counts are full cycles.
- **Primary rate.** The primary rate is the reciprocal of the mean period of the complete cycles. The mean of the per-cycle rates, primary in 2.1.x, rises when the periods vary (+0.13 Hz at 20 % cycle-to-cycle period jitter); it stays in `FullCycle_Rate_Hz`, and `primary_rate_definition = "full_cycle"` restores it. Both are equal within 0.001 Hz for regular vibrato.
- **Figures.** The report figures were redrawn: axes follow the data, units are stated, titles do not overlap, and edges affected by filters are masked.

## Values that change

Primary rate and half-extent; jitter, shimmer and CV of cycles; `Regularity_*`; `Integrated_*` (Core FM); `CoreFM_Web099`; `Dynamics_*`; `ModShape_*`; `SFAMFM_*`; `Research_*`.

## New experimental output

Cycle-to-cycle periodicity (`Periodicity_*`, Research Mode only): how well each vibrato cycle repeats the one before it, on a scale of 0 to 100, with the loss divided without weights into a rate part, an extent part and a shape-and-noise part. A perfect vibrato of any rate, extent, shape or duration scores 100; cycle-to-cycle period jitter of 5 / 10 / 20 % scores 98 / 92 / 77. It is experimental, replaces no other value and has not been validated against listener judgements. Its sensitivity to extent variability is low by construction (40 % variability costs about 5 points).

## Benchmark of the published measurements

The 172 measurements of the 2.1.1 benchmark (27 synthetic vowels and 16 singing excerpts, four estimators) were repeated. On the synthetic vowels the median absolute rate error falls from 0.003-0.005 Hz to 0.002-0.003 Hz and the largest rate error from 0.27 to 0.03 Hz; the half-extent errors are unchanged within 0.07 cents. On the singing excerpts the half-extent is closer to an independent estimate taken from the same F0 contour (median absolute difference: Praat 10.1 -> 3.1 cents, pYIN 3.3 -> 2.2, HPS 6.6 -> 1.7, REAPER 10.1 -> 3.3). The median absolute difference of the rate from the singing reference falls for Praat (0.041 -> 0.025 Hz), pYIN (0.046 -> 0.029) and HPS (0.074 -> 0.037) and rises for REAPER (0.027 -> 0.050).

## Known limits

Listed in `CORRECTIONS_2_2_0.md`. All label thresholds are heuristic and have no normative source. The indices have not been validated against listener judgements.

## Validation

```bash
python tests/validation_suite.py              # 8 checks from 2.0.2
python tests/validation_audit_2_1.py          # 22 checks for 2.1.0 and 2.1.1
python tests/audit_2_2_cycle_regularity.py    # 22 checks
python tests/audit_2_2_dynamics.py            # 24 checks
python tests/audit_2_2_corefm.py              # 21 checks
python tests/audit_2_2_modulation_shape.py    # 15 checks
python tests/audit_2_2_amfm_profile.py        # 20 checks
python tests/audit_2_2_periodicity.py         # 12 checks
```
