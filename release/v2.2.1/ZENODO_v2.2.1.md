# Zenodo deposit: VibratoScope 2.2.1

Author: Tiago Lima Bicalho Cruz

Create this deposit as a **new version** of record 10.5281/zenodo.25214045 (VibratoScope 2.2.0; concept DOI 10.5281/zenodo.15262078). If publishing GitHub release v2.2.1 creates the version automatically, edit that version's metadata instead of creating a second one.

## Metadata

- **Resource type:** Software
- **Title:** VibratoScope: An Open-Source Python Toolkit for Vibrato Analysis in Singing Voice
- **Version:** 2.2.1
- **Publication date:** the date of GitHub release v2.2.1
- **Creator:** Cruz, Tiago Lima Bicalho (ORCID 0000-0002-8355-5436)
- **License:** MIT License
- **Keywords:** vibrato; singing voice; voice science; fundamental frequency; acoustic analysis; vibrato regularity
- **Related identifiers:**
  - https://github.com/tiagolbc/vibratoscope/tree/v2.2.1 (is supplement to, software)
  - 10.5281/zenodo.25214045 (is new version of)

## Description (paste into the description field)

VibratoScope 2.2.1

This version corrects two errors of version 2.2.0 (DOI 10.5281/zenodo.25214045). (1) The SFEEDS pitch method could follow the second, third or sixth harmonic instead of the fundamental. The contour is now compared with a coarse Praat contour and, when it is on a harmonic, put on one harmonic and divided by its number. In the 43 recordings of the benchmark material, the 13 affected ones are now on the correct octave and the other 30 are unchanged. (2) The F0 contour is drawn on the frequency axis of the spectrogram, so a correct contour lies on the first harmonic.

Values that change. Only results of the SFEEDS method, in recordings in which it followed a harmonic. Results of Praat, pYIN, HPS and REAPER are those of 2.2.0. SFEEDS still underestimates the vibrato extent, because it averages F0 over 100 ms.

Validation. Nine regression suites (152 checks) use synthetic signals with known F0, rate, extent and shape, and all checks pass. The corrections, with values before and after, are in CORRECTIONS_2_2_1.md.
