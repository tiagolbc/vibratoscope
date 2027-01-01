# VibratoScope 2.2.1

Author: Tiago Lima Bicalho Cruz

VibratoScope 2.2.1 corrects two errors reported by Sebastian Rosenzweig in issue 7. Values before and after are in `CORRECTIONS_2_2_1.md`.

## Corrections

- **SFEEDS on a harmonic (C26).** With the default Fmax of 1,500 Hz, SFEEDS followed the second, third or sixth harmonic in 10 of 27 synthetic vowels and in 3 of 16 singing excerpts, in the whole note or in part of it. The contour is now compared with a coarse Praat contour, as pYIN and REAPER already were. When it is on a harmonic, it is put on one harmonic and divided by its number. All 13 recordings are now on the correct octave, and the other 30 are unchanged. In a bass note in which the contour changed harmonic, the rate goes from 7.79 to 5.57 Hz (reference 5.47 Hz).
- **F0 contour on the spectrogram (C27).** The contour is drawn on the frequency axis of the spectrogram and lies on the first harmonic. Until 2.2.0 it had an axis of its own. The first view shows six harmonics, and the zoom-out button shows the rest.

## Values that change

Only results of the SFEEDS method, in recordings in which it followed a harmonic. Praat, pYIN, HPS and REAPER give the same results as in 2.2.0, and the benchmark of 2.2.0 remains valid.

## Known limits

SFEEDS still underestimates the half-extent, because it averages F0 over 100 ms: about 10 % at 4.5 Hz, 17 % at 6 Hz and 24 % at 7.5 Hz. Use another pitch method to measure extent.

## Options that restore earlier behaviour

`f0_octave_guard = False` and `spectrogram_shared_f0_axis = False`.

## Validation

Nine regression suites, 152 checks, all pass. The new one is `tests/audit_2_2_1.py` (8 checks).
