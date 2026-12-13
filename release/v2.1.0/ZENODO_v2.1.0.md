# Zenodo deposit: VibratoScope 2.1.0

Author: Tiago Lima Bicalho Cruz

Create this deposit as a **new version** of record 10.5281/zenodo.23670255 (concept DOI 10.5281/zenodo.15262078), using "New version" on that record. If publishing GitHub release v2.1.0 has already created the version automatically, edit that version's metadata with the fields below instead of creating a second one.

## Files to upload

- `VibratoScope_2.1.0_source.zip`: the complete source of tag v2.1.0, from main commit b4a25a3. The SHA-256 is in `SHA256SUMS.txt`.
- Optional: `VibratoScope_2.1.0_Setup.exe` (Windows) and the two macOS DMGs attached to GitHub release v2.1.0.

## Metadata

- **Resource type:** Software
- **Title:** VibratoScope: An Open-Source Python Toolkit for Vibrato Analysis in Singing Voice
- **Version:** 2.1.0
- **Publication date:** 2026-12-09
- **Creator:** Cruz, Tiago Lima Bicalho (ORCID 0000-0002-8355-5436)
- **License:** MIT License
- **Keywords:** vibrato; singing voice; voice science; fundamental frequency; acoustic analysis; Praat
- **Related identifiers:**
  - https://github.com/tiagolbc/vibratoscope/tree/v2.1.0 (is supplement to, software)
  - 10.5281/zenodo.23670255 (is new version of)
- **Additional notes:** If you use VibratoScope in research, please cite the software version you used. When reporting Core FM, state the definition used: 2.1.0 (period-synchronous) or 2.0.3.

## Description (paste into the description field)

VibratoScope 2.1.0 (9 December 2026)

Base and scope. This release follows VibratoScope 2.0.3 (DOI 10.5281/zenodo.23670255). It contains the corrections that resulted from a scientific audit of the desktop analysis modules and the port of the cycle model of VibratoScope Web 0.9.9, developed with Peter Pabon. Every analytic change is listed in CORRECTIONS_2_1_0.md (entries C1 to C24). Each entry gives the affected module, the problem with test values, the change, the result, and the option that restores the earlier behaviour.

Main changes.

(1) Extrema of asymmetric vibrato are read on the raw contour, using a quartic extremum fit, split- and flat-extremum rules and a 20 ms gap rule. For a synthetic vibrato with a 25 % rise fraction, the half-extent is 47.1 cents (2.0.2: 34.3 cents) and the rate is 5.503 Hz (true value 5.5 Hz).

(2) The primary rate is computed from complete cycles between extrema of the same kind. New outputs include same-anchor period jitter, extent shimmer, cycle-shape asymmetry and a shape codebook.

(3) Pitch trackers:
- The pYIN frame length is adaptive, which reduces the extent bias from about -33 % to -45 % to a few percent.
- An octave guard compares pYIN and REAPER contours with a coarse Praat contour and repeats the extraction in a narrower range when they are on a harmonic or a subharmonic.
- HPS, SFEEDS and the harmonic fallback use sub-bin interpolation.
- The adaptive Praat floor is also used in Research Mode.

(4) Core FM:
- The dynamic rate and extent that feed Core FM are averaged over one vibrato period, so periodic non-sinusoidal vibrato is no longer scored as irregular.
- Weights (0.25/0.20/0.10/0.45), caps and labels are unchanged.
- The option corefm_definition = "2.0.3" reproduces the published 2.0.3 values.
- On the synthetic benchmark of the Core FM study, Spearman rho rose from 0.722 to 0.751 and the minimum score of 168 periodic signals rose from 92.34 to 95.51.

(5) Further corrections concern band-pass edge transients, the rHE middle line, the Sample Entropy template count, the regularity PCA sign, AM/FM harmonic amplitude and lag convention, the Research Profile, vibrato dynamics, modulation shape and the complexity panel. The web 0.9.9 Core FM is reported as a separate index, and an F0 noise-floor diagnostic was added.

Values from 2.0.x and 2.1.0 are not interchangeable for the half-extent of asymmetric vibrato, rate variability, jitter, rHE and Core FM.

Validation. Two regression suites (tests/validation_suite.py, 8 checks; tests/validation_audit_2_1.py, 22 checks) use synthetic signals with known rate, extent and shape, and all checks pass. Builds for Windows and for macOS (Apple Silicon and Intel) run both suites and a headless self-test of the packaged application, which tracks a synthetic 5.5 Hz, 50-cent vibrato tone with Praat. Validation on real voices with reference values remains to be done. Core FM is an exploratory composite index without perceptual validation.

Known limitations:
- SFEEDS extent is biased by -12 % to -19 % (0.1 s frame).
- RQA has no Theiler window.
- AM/FM analysis cannot separate source and filter contributions.
- Rise/fall RFC symmetry is limited by the 15 Hz band-pass.
