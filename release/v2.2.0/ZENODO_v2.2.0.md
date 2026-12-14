# Zenodo deposit: VibratoScope 2.2.0

Author: Tiago Lima Bicalho Cruz

Create this deposit as a **new version** of record 10.5281/zenodo.25185748 (VibratoScope 2.1.1; concept DOI 10.5281/zenodo.15262078), using "New version" on that record. If publishing GitHub release v2.2.0 creates the version automatically, edit that version's metadata with the fields below instead of creating a second one.

## Files to upload

- `VibratoScope_2.2.0_source.zip`: the complete source of tag v2.2.0. The SHA-256 is in `SHA256SUMS.txt`.
- Optional: `VibratoScope_2.2.0_Setup.exe` (Windows) and the two macOS DMGs attached to GitHub release v2.2.0.

## Metadata

- **Resource type:** Software
- **Title:** VibratoScope: An Open-Source Python Toolkit for Vibrato Analysis in Singing Voice
- **Version:** 2.2.0
- **Publication date:** the date of GitHub release v2.2.0
- **Creator:** Cruz, Tiago Lima Bicalho (ORCID 0000-0002-8355-5436)
- **License:** MIT License
- **Keywords:** vibrato; singing voice; voice science; fundamental frequency; acoustic analysis; vibrato regularity
- **Related identifiers:**
  - https://github.com/tiagolbc/vibratoscope/tree/v2.2.0 (is supplement to, software)
  - 10.5281/zenodo.25185748 (is new version of)
- **Additional notes:** If you use VibratoScope in research, please cite the software version you used. When reporting Core FM, state the definition used: 2.2 (default from 2.2.0), 2.0.3+period_sync (2.1.x) or 2.0.3.

## Description (paste into the description field)

VibratoScope 2.2.0

This version corrects the modules that describe vibrato beyond rate and half-extent: cycle variability, nonlinear regularity, Core FM, dynamic analysis, modulation shape, source-filter AM/FM and the Research Profile. The corrections follow an audit of version 2.1.1 (DOI 10.5281/zenodo.25185748) in which a defect was counted only when the function of 2.1.1, called with a synthetic signal of known truth, returned the wrong number. Each correction has a regression test, and the full list with values before and after is in CORRECTIONS_2_2_0.md.

Main corrections. (1) The F0 track and the audio share one time origin, which corrects the AM/FM correlation. (2) Vibrato extrema are timed on the contour low-passed at 20 Hz and read on the unfiltered contour, so cycle-to-cycle jitter is no longer smoothed by the band-pass filter, and jitter measures use complete cycles. (3) Sample Entropy and the recurrence measures are computed on a detrended series with a fixed number of points per vibrato period and do not depend on the vibrato rate, the contour sampling rate or the note duration. (4) Core FM does not depend on duration or start phase, is not reported without vibrato or with a missing component, scores each selected region on its own, and measures variability about a slow trend. (5) Onset, release, fragmentation, drift and phase slips of the dynamic analysis follow corrected definitions. (6) Harmonic content of the modulation is measured in a band that keeps the second and third harmonics, and asymmetries are signed. (7) Harmonic levels are demodulated along each harmonic of F0, and AM/FM coupling is evaluated at once and twice the vibrato rate. (8) The Research Profile tests cycle-to-cycle variability before envelope shape. (9) The primary rate is the reciprocal of the mean period of the complete cycles; the mean of the per-cycle rates, primary in 2.1.x, is kept as a separate output and is equal to it for regular vibrato. (10) The report figures were redrawn.

New experimental output. A cycle-to-cycle periodicity index (Research Mode) expresses how well each vibrato cycle repeats the one before it, with the loss divided without weights into rate, extent and shape-and-noise parts. It replaces no other value and has not been validated against listener judgements.

Values that change. Primary rate and half-extent, cycle jitter, shimmer and CV, and the outputs named Regularity, Integrated (Core FM), CoreFM_Web099, Dynamics, ModShape, SFAMFM and Research are not comparable with those of 2.1.1. The option corefm_definition = "2.0.3" or "2.0.3+period_sync" reproduces the earlier Core FM definitions.

Benchmark. The 172 measurements of the 2.1.1 benchmark (27 synthetic vowels and 16 singing excerpts, four pitch estimators) were repeated. On the synthetic vowels the median absolute rate error falls from 0.003-0.005 Hz to 0.002-0.003 Hz and the largest rate error from 0.27 to 0.03 Hz; half-extent errors are unchanged within 0.07 cents. On the singing excerpts the half-extent is closer to an independent estimate taken from the same F0 contour, and the rate is closer to the reference for three of the four estimators.

Limits. Label thresholds are heuristic and have no normative source. The regularity indices have not been validated against listener judgements. Further limits are listed in CORRECTIONS_2_2_0.md.

Validation. Eight regression suites (144 checks) use synthetic signals with known rate, extent, shape and irregularity, and all checks pass.
