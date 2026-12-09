# -*- mode: python ; coding: utf-8 -*-
# VibratoScope Windows build (one-folder). Author: Tiago Lima Bicalho Cruz.
#   python -m PyInstaller --noconfirm --clean packaging/vibratoscope_windows.spec
# Produces dist/VibratoScope/VibratoScope.exe; the NSIS script in installer/
# packages that folder.
from PyInstaller.utils.hooks import collect_data_files

ROOT = SPECPATH + "/.."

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
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="VibratoScope",
    debug=False, strip=False, upx=False,
    console=False,
    icon=ROOT + "/logo.ico",
    version=ROOT + "/version.txt",
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="VibratoScope")
