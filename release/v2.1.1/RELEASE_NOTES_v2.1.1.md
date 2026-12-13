# VibratoScope 2.1.1

Author: Tiago Lima Bicalho Cruz

VibratoScope 2.1.1 adds one correction to 2.1.0: an octave guard for the pYIN and REAPER pitch trackers (entry C25 in `CORRECTIONS_2_1_0.md`). No other analytic code changed. Praat, HPS and SFEEDS results are identical to 2.1.0.

## What was wrong

With the default search range of 50 to 1,500 Hz, two errors appeared in the benchmark of 27 synthetic vowels and 16 sung notes:

- pYIN followed the second or third harmonic of two baritone notes (medians of 432 Hz and 1,036 Hz, where Praat gave 215 Hz and 353 Hz).
- REAPER followed subharmonics of a synthetic /i/ at C4 (median of 65 Hz for a 262 Hz voice) and jumped by an octave in 3 to 25 % of the frames of six sung notes.

The jumps were measured as vibrato. Rate errors reached +2.4 Hz and half-extent errors +169 cents, and the summary status was "ok".

## What changed

- pYIN and REAPER contours are compared with a coarse Praat contour of the same samples. The Praat contour is used for the octave only.
- If 2 % or less of the voiced frames are more than 400 cents from that contour, the result is returned unchanged and is identical to 2.1.0.
- Otherwise the tracker is run again in a range around the Praat contour (about 250 cents below and 350 cents above a sustained note).
- The summary has a new column, `F0_OctaveGuard_Status`: `agrees`, `corrected`, `unresolved`, `no_reference`, `disabled`, or `not_applicable` for the other trackers. It also reports the reference median, the fraction of frames away from the reference, and the range used.
- `f0_octave_guard=False` in the analysis options returns the 2.1.0 contour.

## Result on the benchmark

| Tracker | Unchanged | Corrected | Unresolved |
|---|---|---|---|
| pYIN (43 files) | 41 | 2 | 0 |
| REAPER (43 files) | 34 | 8 | 1 |

The unresolved case is the synthetic /i/ at C4 with a 5 Hz vibrato: in the narrower range REAPER marks 82 % of the frames unvoiced, so the first contour is returned and flagged.

## Limits

- The guard depends on the Praat contour. If Praat and the tracker follow the same harmonic, no error is detected.
- The guard removes octave errors only. In the two corrected synthetic /i/ at C4, about 6 % of the REAPER frames still deviate by up to 190 cents in isolated frames, so REAPER half-extent remains unreliable for these signals.
- REAPER returns F0 in steps of one sample period of its internal rate (about 41 cents at C5). This is unchanged.

## Validation

- `tests/validation_suite.py`: 8 checks.
- `tests/validation_audit_2_1.py`: 22 checks (two new checks for C25).

## Downloads

- `VibratoScope_2.1.1_Setup.exe`: Windows 64-bit installer.
- `VibratoScope_2.1.1_macOS_arm64.dmg`: macOS on Apple Silicon.
- `VibratoScope_2.1.1_macOS_x86_64.dmg`: macOS on Intel.

The binaries are not code-signed. On macOS, open the app the first time with right-click, then Open.
