# 🎵 VibratoScope 2.0.2

**VibratoScope** is an open-source Python environment for high-resolution analysis of vocal vibrato, designed for voice science, singing voice research, vocal pedagogy, and professional voice applications.

Version **2.0.2** represents a major evolution from the original JOSS-era release. The desktop application now uses **PySide6** and includes expanded research-oriented analysis, visualization, export, and numerical validation.

> **JOSS submission snapshot:** the historical software version associated with JOSS review **openjournals/joss-reviews#10085** is preserved unchanged in the branch [`joss-submission-10085`](https://github.com/tiagolbc/vibratoscope/tree/joss-submission-10085). The `main` branch now tracks active VibratoScope development.


## GUI preview

![VibratoScope 2.0.2 GUI](docs/images/gui_v2_0_2.png)

## Current desktop version

**VibratoScope 2.0.2**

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
- Automatic vibrato-cycle analysis.
- Rate and extent analysis with sub-sample refinement.
- Nonlinear regularity analysis.
- Vibrato dynamics and time-varying analysis.
- Research-oriented profiles and exports.
- Integrated regularity analysis / Core FM-oriented outputs.
- Modulation-shape analysis.
- Complexity-oriented measures.
- Experimental source-filter AM/FM analysis.
- CSV and graphical exports.
- Audio recording support.
- English and Brazilian Portuguese manuals included with the release.

## Numerical corrections and validation in 2.0.2

Version 2.0.2 includes corrections to timing, cycle-extrema refinement, dynamic extent, HPS alignment, spectrogram axes, modulation-shape analysis, and related calculations.

The reproducible numerical regression suite is located at:

```text
tests/validation_suite.py
```

It covers eight reference checks, including:

1. exact 100 Hz resampling grid;
2. vibrato rate and half-extent on synthetic sinusoidal contours;
3. protection against artificial grid-related jitter;
4. Research Profile rate and HoE behavior;
5. Dynamic Extent invariance across vibrato rates;
6. classification of fast sinusoidal modulation;
7. preservation of non-sinusoidal modulation shape;
8. HPS alignment on known harmonic signals.

Detailed outputs are provided in:

- `VALIDATION_RESULTS.csv`
- `CORRECTIONS_AND_VALIDATION.md`

## Installation

Python 3.9+ is recommended.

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

If you use VibratoScope in research, cite the software version used. The project has been archived on Zenodo and the repository contains a `CITATION.cff` file for citation export.

Previous project DOI used by the repository:

https://doi.org/10.5281/zenodo.15519845

## License

MIT License. See [`LICENSE`](LICENSE).
