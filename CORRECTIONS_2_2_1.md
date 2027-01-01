# VibratoScope 2.2.1 - corrections to SFEEDS and to the spectrogram

Author: Tiago Lima Bicalho Cruz

Version 2.2.1 corrects two errors reported by Sebastian Rosenzweig in issue 7 of the repository, during the JOSS review of an earlier version, and still present in 2.2.0. The entries continue the numbering of `CORRECTIONS_2_1_0.md`.

## Values that change

Only results obtained with the **SFEEDS** pitch method change, and only for recordings in which SFEEDS followed a harmonic. Results of Praat, pYIN, HPS and REAPER are the same as in 2.2.0. The benchmark published with 2.2.0 does not use SFEEDS and remains valid.

## Test material

The 27 synthetic vowels (known F0, rate and half-extent) and the 16 singing excerpts of the benchmark, 22.05 kHz, search range 50 to 1,500 Hz. Rate and half-extent are those of the complete program.

### C26. SFEEDS on a harmonic instead of the fundamental (`pitch.py`, `sfeeds.py`, `gui_pyside6_fixed.py`)

- **Problem.**
  - SFEEDS starts from the strongest spectral peak between 50 Hz and Fmax. When a formant makes a harmonic stronger than the fundamental, the tests of the method do not always return to F0.
  - With the default Fmax of 1,500 Hz, the whole contour was on the third or the sixth harmonic in 8 of the 27 vowels (all /a/ at C3 and C4, two /u/ at C3), and part of it in two more (30 % and 5 % of the frames). The file of the report, /a/ at C4, gave 787 Hz for a voice of 262 Hz.
  - In 3 of the 16 singing excerpts (two baritones and a bass), 83 to 96 % of the frames were on the second or third harmonic. The contour changed harmonic within the note.
  - Lowering Fmax to 700 Hz corrected the /a/ files and not the /u/ files.
- **Change.**
  - The contour is compared with the coarse Praat contour already used for pYIN and REAPER (C25). If 2 % of the voiced frames or fewer are more than 400 cents away, it is returned unchanged.
  - Otherwise the harmonic number of each frame is found, and the most frequent number is kept. Frames on another harmonic are measured again at the kept one, with the same 100 ms frame and the same spectrum (`sfeeds.measure_harmonic`). The contour is then divided by the harmonic number.
  - pYIN and REAPER are run again in a narrower range. This was tried for SFEEDS and rejected. It gave the right octave, but in the baritone note BT02 the fundamental is about 22 dB below the third harmonic, and the rate measured on it was 7.0 Hz where the other methods give 4.7 Hz. All harmonics have the same rate and the same extent in cents, so both are measured on the strong one.
  - The summary fields `F0_OctaveGuard_*` are now filled for SFEEDS. The new field `F0_OctaveGuard_SFEEDS_Harmonic` gives the harmonic used (1 is the fundamental). The search range is not changed.
- **Result.** All 13 recordings are on the correct octave. The other 30 are identical to 2.2.0.

| Recording | Frames away from F0 (2.2.0) | Median F0 (Hz), 2.2.0 -> 2.2.1 | Rate (Hz), 2.2.0 -> 2.2.1 (reference) | Half-extent (cents), 2.2.0 -> 2.2.1 (reference) |
|---|---|---|---|---|
| /a/ C4, 6 Hz (file of the report) | 100 % | 787.3 -> 262.4 | 6.004 -> 6.004 (6.000) | 42.6 -> 42.6 (50) |
| /a/ C3, 7 Hz | 100 % | 795.5 -> 132.6 | 7.006 -> 7.006 (7.000) | 66.9 -> 66.9 (80) |
| /u/ C3, 7 Hz | 30 % | 133.8 -> 130.8 | 7.017 -> 7.001 (7.000) | 61.5 -> 61.5 (80) |
| Baritone BT02, F4 | 83 % | 1043.9 -> 351.6 | 4.716 -> 4.720 (4.713) | 58.6 -> 66.9 (54.2) |
| Baritone BT09, A3 | 86 % | 418.9 -> 217.9 | 5.601 -> 5.671 (5.643) | 83.9 -> 88.3 (71.9) |
| Bass BS10, Ab3 | 96 % | 436.8 -> 211.8 | 7.791 -> 5.565 (5.473) | 224.7 -> 93.9 (99.1) |

The reference of the singing excerpts is a measurement by another method, not a ground truth. For BT02 and BT09 the other four methods of the program give 71 to 80 and 86 to 102 cents.

- **Limits.**
  - SFEEDS still underestimates the half-extent, because each F0 value averages 100 ms. Use another method for extent.
  - The mean F0 of the corrected notes is within 7 cents of the target or of Praat. In notes that needed no correction it is within 9 cents.
  - The octave is decided by the Praat contour. If that contour is an octave off for most of a note, the correction follows it. The field `F0_OctaveGuard_Status` shows when a correction was made.
- **Earlier behaviour.** `f0_octave_guard = False` in the analysis options, or `octave_guard=False` in `pitch.extract_pitch_with_sfeeds`.

### C27. F0 contour and spectrogram on different frequency axes (`spectrogram.py`, `gui_pyside6_fixed.py`)

- **Problem.** The spectrogram was drawn from 0 to 5,000 Hz and the F0 contour on a second axis, on the right, from Fmin to Fmax. A correct contour did not lie on the first harmonic, and a contour on a wrong harmonic could not be recognized. The zoom buttons changed one axis and not the other.
- **Change.**
  - The contour is drawn on the frequency axis of the spectrogram, for the four spectrogram types.
  - The first view extends to six times the median F0, from 1,000 to 5,000 Hz, because on a 5,000 Hz axis a vibrato of 50 cents at C4 is less than 2 pixels high. The rest of the spectrogram is reached with the zoom-out button. The constant-Q spectrogram keeps its full logarithmic axis.
  - The zoom buttons no longer leave the area of the spectrogram, and they keep the F0 contour in view.
- **Result.** For a voice at 262 Hz with vibrato, the drawn contour is within 8 Hz of the strongest drawn point of the first harmonic (standard and mel), 15 Hz (narrow-band) and 6 Hz (constant-Q), which is the resolution of each image.
- **No measured value changes.**
- **Earlier behaviour.** `spectrogram_shared_f0_axis = False` in the analysis options, or `shared_f0_axis=False` in `spectrogram.plot_spectrogram`.

## Validation

`tests/audit_2_2_1.py` has 8 checks for these corrections. With the 144 checks of the earlier suites, 152 checks pass.
