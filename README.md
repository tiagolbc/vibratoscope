# 🎵 VibratoScope 2.2.1

**VibratoScope** is an open-source Python environment for high-resolution analysis of vocal vibrato, designed for voice science, singing voice research, vocal pedagogy, and professional voice applications.

Version **2.2.1** corrects the SFEEDS pitch method, which could follow a harmonic instead of the fundamental, and draws the F0 contour on the frequency axis of the spectrogram; see [`CORRECTIONS_2_2_1.md`](CORRECTIONS_2_2_1.md) and the [release notes](release/v2.2.1/RELEASE_NOTES_v2.2.1.md). Results of the other pitch methods are the same as in 2.2.0.

Version **2.2.0** corrects the modules that describe vibrato beyond rate and half-extent (cycle variability, nonlinear regularity, Core FM, dynamics, modulation shape, source-filter AM/FM and the Research Profile) after an audit of 2.1.1; see [`CORRECTIONS_2_2_0.md`](CORRECTIONS_2_2_0.md) and the [release notes](release/v2.2.0/RELEASE_NOTES_v2.2.0.md). Results of 2.2.0 are not comparable with 2.1.1 for those modules, and `corefm_definition = "2.0.3"` reproduces the earlier Core FM.

Version **2.1.1** added an octave guard for the pYIN and REAPER trackers to 2.1.0 (correction C25). Version 2.1.0 is a research release. A scientific audit of 2.0.2 led to measurement corrections, the port of the cycle model of VibratoScope Web 0.9.9 (developed with Peter Pabon), a corrected Core FM definition, and an extended validation suite. Every analytic change is documented in [`CORRECTIONS_2_1_0.md`](CORRECTIONS_2_1_0.md).

> **JOSS submission snapshot:** the historical software version associated with JOSS review **openjournals/joss-reviews#10085** is preserved unchanged in the branch [`joss-submission-10085`](https://github.com/tiagolbc/vibratoscope/tree/joss-submission-10085). The `main` branch now tracks active VibratoScope development.


## GUI preview

![VibratoScope 2.0.2 GUI](docs/images/gui_v2_0_2.png)

## Current desktop version

**VibratoScope 2.2.1**

Main launcher:

```bash
python run.py
```

Main graphical interface:

```text
gui_pyside6_fixed.py
```

## Highlights

- Modern **PySide6** desktop interface.
- Multiple F0/pitch extraction methods, including:
  - Praat/Parselmouth
  - YIN / pYIN
  - Harmonic Product Spectrum (HPS)
  - REAPER, when the optional `pyreaper` dependency is installed
  - SFEEDS
- Interactive audio, waveform, spectrogram, and ROI-based analysis.
- Automatic vibrato-cycle analysis with the Web 0.9.9 cycle model: raw-contour extremum refinement, split- and flat-extremum rules, and a 20 ms gap rule.
- Complete-cycle rate (same-kind extrema) as the primary rate, with rate CV, same-anchor period jitter and extent shimmer, and cycle-shape measures (amplitude and duration asymmetry).
- Rate and extent analysis with sub-sample refinement.
- Nonlinear regularity analysis.
- Vibrato dynamics and time-varying analysis.
- Research-oriented profiles and exports.
- Integrated regularity analysis and the Core FM index (period-synchronous definition from 2.1.0; the published 2.0.3 values remain available), plus the Web 0.9.9 Core FM as a separate index.
- Shape codebook of the cycle waveform and an F0 noise-floor diagnostic.
- Modulation-shape analysis.
- Complexity-oriented measures.
- Experimental source-filter AM/FM analysis.
- CSV and graphical exports.
- Audio recording support.
- English and Brazilian Portuguese manuals included with the release.

## What changed in 2.1.0 and 2.1.1

The corrections are listed in [`CORRECTIONS_2_1_0.md`](CORRECTIONS_2_1_0.md) (entries C1 to C24 for 2.1.0, and C25 for 2.1.1). Each entry gives the module, the problem with test values, the change, the result, and the option that restores the earlier behaviour. The main changes are:

- **Rate and extent of asymmetric vibrato.** Extrema are read on the raw contour. For a vibrato with a 25 % rise fraction, the half-extent is 47.1 cents (2.0.2: 34.3 cents) and the rate is 5.503 Hz (true value 5.5 Hz).
- **Edge handling and rHE.** Band-pass edge transients no longer inflate rate variability. The rHE middle line no longer has a -18 % bias.
- **Pitch trackers.** The pYIN extent bias falls from about -33 % to -45 % to a few percent. HPS, SFEEDS and the harmonic fallback use sub-bin interpolation. The adaptive Praat floor is also used in Research Mode. pYIN and REAPER contours are compared with a coarse Praat contour and, when they are on a harmonic or a subharmonic, extracted again in a narrower range (C25, added in 2.1.1).
- **Core FM.** The dynamic rate and extent that feed Core FM are averaged over one vibrato period, so periodic non-sinusoidal vibrato is no longer scored as irregular. Weights, caps and labels are unchanged. Setting `corefm_definition = "2.0.3"` reproduces the published 2.0.3 values.
- **Other modules.** Corrections were made to Sample Entropy, the regularity PCA, AM/FM coupling, the Research Profile, vibrato dynamics, modulation shape and the complexity panel.

Values from 2.0.x and 2.1.0 are not interchangeable for the half-extent of asymmetric vibrato, rate variability, jitter, rHE and Core FM.

## Validation

Nine reproducible regression suites are included:

```bash
python tests/validation_suite.py       # 8 checks from 2.0.2
python tests/validation_audit_2_1.py   # 22 checks for the 2.1.0 and 2.1.1 corrections
python tests/audit_2_2_cycle_regularity.py   # 22 checks for the 2.2.0 corrections
python tests/audit_2_2_dynamics.py           # 24 checks
python tests/audit_2_2_corefm.py             # 21 checks
python tests/audit_2_2_modulation_shape.py   # 15 checks
python tests/audit_2_2_amfm_profile.py       # 20 checks
python tests/audit_2_2_periodicity.py        # 12 checks (experimental periodicity index)
python tests/audit_2_2_1.py                  # 8 checks for the 2.2.1 corrections
```

`tests/test_audio_to_vibrato.py` starts from sound instead of an ideal contour: each pitch method, followed by the cycle analysis, has to recover the rate and extent of a rendered vibrato. To run everything with `pytest`, as GitHub Actions does at each push and pull request:

```bash
python -m pip install -r tests/requirements.txt
python -m pytest
```

All checks use synthetic signals with known rate, extent and shape. Further outputs are in `VALIDATION_RESULTS.csv` and `CORRECTIONS_AND_VALIDATION.md`.

## Installers

The Windows installer and the macOS disk images (Apple Silicon and Intel) are attached to the GitHub release. They are built by the GitHub Actions workflow in `.github/workflows/build.yml`. Each build runs both validation suites and a headless self-test of the packaged application (`VibratoScope --selftest result.json`).

To build locally:

- **Windows:** `packaging\build_windows.ps1` (requires Python 3.11 and NSIS).
- **macOS:** `packaging/build_macos.sh`.

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/tiagolbc/vibratoscope.git
cd vibratoscope
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

### Optional REAPER support

REAPER pitch extraction uses the optional `pyreaper` package and may require additional build tools depending on the operating system.

## Manuals

The repository includes the current PySide6 manuals in English and Brazilian Portuguese:

- `VibratoScope_Manual_EN_PySide6.pdf`
- `VibratoScope_Manual_PTBR_PySide6.pdf`

Editable DOCX versions are also included.

## Web version

**VibratoScope Web Lite** is available separately at:

https://www.vibratoscope.com

The web and desktop versions are related tools but are maintained as distinct implementations.

## Historical JOSS submission

The JOSS review began from an earlier generation of VibratoScope. To keep the scientific review reproducible while allowing active software development to continue, that exact repository state is preserved at:

[`joss-submission-10085`](https://github.com/tiagolbc/vibratoscope/tree/joss-submission-10085)

JOSS review thread:

https://github.com/openjournals/joss-reviews/issues/10085

## Citation

If you use VibratoScope in research, cite the software version used. The project is archived on Zenodo, and the repository contains a `CITATION.cff` file for citation export. When you report Core FM, state the definition used: 2.1.0 (period-synchronous) or 2.0.3.

Previous project DOI used by the repository:

https://doi.org/10.5281/zenodo.15519845

## License

MIT License. See [`LICENSE`](LICENSE).
