# Zenodo deposit: VibratoScope 2.1.1

Author: Tiago Lima Bicalho Cruz

Create this deposit as a **new version** of record 10.5281/zenodo.23670255 (concept DOI 10.5281/zenodo.15262078), using "New version" on that record. If publishing GitHub release v2.1.1 has already created the version automatically, edit that version's metadata with the fields below instead of creating a second one.

Version 2.1.0 has no GitHub tag. If it was not deposited on Zenodo either, 2.1.1 is the first deposit after 2.0.3 and carries all changes of 2.1.0. The description below covers both.

## Files to upload

- `VibratoScope_2.1.1_source.zip`: the complete source of tag v2.1.1. The SHA-256 is in `SHA256SUMS.txt`.
- Optional: `VibratoScope_2.1.1_Setup.exe` (Windows) and the two macOS DMGs attached to GitHub release v2.1.1.

## Metadata

- **Resource type:** Software
- **Title:** VibratoScope: An Open-Source Python Toolkit for Vibrato Analysis in Singing Voice
- **Version:** 2.1.1
- **Publication date:** the date of GitHub release v2.1.1
- **Creator:** Cruz, Tiago Lima Bicalho (ORCID 0000-0002-8355-5436)
- **License:** MIT License
- **Keywords:** vibrato; singing voice; voice science; fundamental frequency; acoustic analysis; Praat
- **Related identifiers:**
  - https://github.com/tiagolbc/vibratoscope/tree/v2.1.1 (is supplement to, software)
  - 10.5281/zenodo.23670255 (is new version of)
- **Additional notes:** If you use VibratoScope in research, please cite the software version you used. When reporting Core FM, state the definition used: 2.1.0 (period-synchronous) or 2.0.3.

## Description (paste into the description field)

VibratoScope 2.1.1

Correction in 2.1.1. This version adds an octave guard for the pYIN and REAPER pitch trackers to 2.1.0 (entry C25 in CORRECTIONS_2_1_0.md). With the default search range of 50 to 1,500 Hz, pYIN followed the second or third harmonic of two baritone notes, and REAPER followed subharmonics of a synthetic /i/ at C4 and jumped by an octave in part of six sung notes. The jumps were measured as vibrato, with rate errors up to +2.4 Hz and half-extent errors up to +169 cents. pYIN and REAPER contours are now compared with a coarse Praat contour, which is used for the octave only. If more than 2 % of the voiced frames are more than 400 cents away, the tracker is run again in a range around that contour. Contours that agree are returned unchanged. In a benchmark of 27 synthetic vowels and 16 sung notes, 41 pYIN contours were unchanged and 2 were corrected; 34 REAPER contours were unchanged, 8 were corrected and 1 remained unresolved and is flagged. The outcome is reported in the summary as F0_OctaveGuard_Status, and the option f0_octave_guard = False returns the 2.1.0 contour. Praat, HPS and SFEEDS results are identical to 2.1.0. No other analytic code changed.

Limits of the correction. The guard depends on the Praat contour, so an error shared by Praat and the tracker is not detected. It removes octave errors only: for the synthetic /i/ at C4, REAPER half-extent remains unreliable. REAPER returns F0 in steps of about 41 cents at C5.

Changes carried over from 2.1.0. Version 2.1.0 followed VibratoScope 2.0.3 (DOI 10.5281/zenodo.23670255). It contains the corrections that resulted from a scientific audit of the desktop analysis modules and the port of the cycle model of VibratoScope Web 0.9.9, developed with Peter Pabon (entries C1 to C24 in CORRECTIONS_2_1_0.md):

(1) Extrema of asymmetric vibrato are read on the raw contour, using a quartic extremum fit, split- and flat-extremum rules and a 20 ms gap rule.

(2) The primary rate is computed from complete cycles between extrema of the same kind. New outputs include same-anchor period jitter, extent shimmer, cycle-shape asymmetry and a shape codebook.

(3) The pYIN frame length is adaptive; HPS, SFEEDS and the harmonic fallback use sub-bin interpolation; the adaptive Praat floor is also used in Research Mode.

(4) The dynamic rate and extent that feed Core FM are averaged over one vibrato period. Weights, caps and labels are unchanged, and corefm_definition = "2.0.3" reproduces the published 2.0.3 values.

(5) Further corrections concern band-pass edge transients, the rHE middle line, the Sample Entropy template count, the regularity PCA sign, AM/FM coupling, the Research Profile, vibrato dynamics, modulation shape and the complexity panel.

Values from 2.0.x and 2.1.x are not interchangeable for the half-extent of asymmetric vibrato, rate variability, jitter, rHE and Core FM.

Validation. Two regression suites (tests/validation_suite.py, 8 checks; tests/validation_audit_2_1.py, 22 checks) use synthetic signals with known rate, extent and shape, and all checks pass.
