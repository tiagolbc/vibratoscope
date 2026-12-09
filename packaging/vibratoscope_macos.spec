# -*- mode: python ; coding: utf-8 -*-
# VibratoScope macOS build (run on a Mac; PyInstaller cannot cross-compile).
# Author: Tiago Lima Bicalho Cruz.
#   python3 -m PyInstaller --noconfirm --clean packaging/vibratoscope_macos.spec
# Produces dist/VibratoScope.app; packaging/build_macos.sh also makes the DMG.
from PyInstaller.utils.hooks import collect_data_files

ROOT = SPECPATH + "/.."
VERSION = "2.1.0"

a = Analysis(
    [ROOT + "/run.py"],
    pathex=[ROOT],
    binaries=[],
    datas=[
        (ROOT + "/logo.png", "."),
        (ROOT + "/logo.ico", "."),
        (ROOT + "/LICENSE", "."),
        (ROOT + "/VibratoScope_Manual_EN_PySide6.pdf", "docs"),
        (ROOT + "/VibratoScope_Manual_PTBR_PySide6.pdf", "docs"),
    ] + collect_data_files("librosa"),
    hiddenimports=["parselmouth", "soundfile", "sounddevice", "psutil", "selftest"],
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "jupyter", "notebook",
              "pytest", "torch", "torchvision", "torchaudio", "tensorflow", "cv2", "sklearn"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VibratoScope",
          console=False, upx=False, argv_emulation=False)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="VibratoScope")
app = BUNDLE(
    coll,
    name="VibratoScope.app",
    icon=ROOT + "/logo.png",
    bundle_identifier="br.ufmg.vibratoscope",
    version=VERSION,
    info_plist={
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "NSHumanReadableCopyright": "Copyright 2025-2026 Tiago Lima Bicalho Cruz. MIT License.",
        "NSMicrophoneUsageDescription": "VibratoScope uses the microphone to record singing for vibrato analysis.",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "11.0",
    },
)
