# VibratoScope 2.1.0

Author: Tiago Lima Bicalho Cruz

VibratoScope 2.1.0 is a research release. A scientific audit of 2.0.2 led to measurement corrections, to the port of the cycle model of VibratoScope Web 0.9.9 (developed with Peter Pabon), to a corrected Core FM definition, and to an extended validation suite. Every analytic change is listed with its evidence in `CORRECTIONS_2_1_0.md` (entries C1 to C24).

## Main changes

- **Asymmetric vibrato.** Extrema are now read on the raw contour, using the web 0.9.9 cycle model: a quartic extremum fit, split- and flat-extremum rules, and a 20 ms gap rule. For a vibrato with a 25 % rise fraction, the half-extent is 47.1 cents (2.0.2: 34.3 cents) and the rate is 5.503 Hz (true value 5.5 Hz).
- **Primary rate.** Rate now comes from complete cycles, measured between extrema of the same kind. New outputs include same-anchor period jitter and extent shimmer, cycle-shape asymmetry and a shape codebook.
- **Pitch trackers.**
  - The pYIN extent bias falls from about -33 % to -45 % to a few percent.
  - pYIN and REAPER contours are compared with a coarse Praat contour. When more than 2 % of the frames are on a harmonic or a subharmonic, the tracker is run again in a narrower range, and the outcome is reported as `F0_OctaveGuard_Status` (C25).
  - HPS, SFEEDS and the harmonic fallback use sub-bin interpolation.
  - The adaptive Praat floor is also used in Research Mode.
- **Core FM.**
  - The dynamic rate and extent that feed Core FM are averaged over one vibrato period. Periodic non-sinusoidal vibrato is no longer scored as irregular.
  - Weights, caps and labels are unchanged.
  - `corefm_definition = "2.0.3"` reproduces the published 2.0.3 values.
  - The web 0.9.9 Core FM is reported as a separate index.
- **Other modules.** Corrections were made to edge handling, rHE, Sample Entropy, the regularity PCA, AM/FM coupling, the Research Profile, vibrato dynamics, modulation shape and the complexity panel. A new F0 noise-floor diagnostic is added.

Values from 2.0.x and 2.1.0 are not interchangeable for the half-extent of asymmetric vibrato, rate variability, jitter, rHE and Core FM.

## Packaging

- The splash screen, window header and window icon now load the VibratoScope logo from the application bundle, so they appear in the installed program.
- In Research Mode, source-filter AM/FM, the Research Profile and modulation shape stay enabled when the Analysis Options dialog is reopened before an analysis (C24).

## Validation

- `tests/validation_suite.py`: 8 checks.
- `tests/validation_audit_2_1.py`: 22 checks.

Both suites use synthetic signals with known rate, extent and shape. Every build runs both suites. It then runs a headless self-test of the packaged application, which tracks a synthetic 5.5 Hz, 50-cent vibrato tone with Praat.

## Downloads

- `VibratoScope_2.1.0_Setup.exe`: Windows 64-bit installer. It installs per user and includes the English and Portuguese manuals.
- `VibratoScope_2.1.0_macOS_arm64.dmg`: macOS on Apple Silicon.
- `VibratoScope_2.1.0_macOS_x86_64.dmg`: macOS on Intel.

The binaries are not code-signed. On macOS, open the app the first time with right-click, then Open.
