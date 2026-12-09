#!/bin/bash
# Build the VibratoScope macOS app and DMG. Author: Tiago Lima Bicalho Cruz.
# Run on a Mac (Apple Silicon or Intel) with Python 3.11:
#   chmod +x packaging/build_macos.sh && ./packaging/build_macos.sh
set -e
cd "$(dirname "$0")/.."
VERSION="2.1.0"
# numba/llvmlite no longer publish macOS Intel wheels for their newest releases;
# --only-binary makes pip pick the newest version that has a wheel for this platform.
python3 -m pip install --only-binary=numba,llvmlite -r requirements.txt pyinstaller pillow
python3 tests/validation_suite.py
python3 tests/validation_audit_2_1.py
python3 -m PyInstaller --noconfirm --clean packaging/vibratoscope_macos.spec
# headless self-test of the bundled app
"dist/VibratoScope.app/Contents/MacOS/VibratoScope" --selftest /tmp/vibratoscope_selftest.json
cat /tmp/vibratoscope_selftest.json
ARCH=$(uname -m)
DMG="dist/VibratoScope_${VERSION}_macOS_${ARCH}.dmg"
rm -f "$DMG"
mkdir -p dist/dmg && rm -rf dist/dmg/* && cp -R "dist/VibratoScope.app" dist/dmg/ && ln -s /Applications dist/dmg/Applications
cp VibratoScope_Manual_EN_PySide6.pdf VibratoScope_Manual_PTBR_PySide6.pdf LICENSE CORRECTIONS_2_1_0.md dist/dmg/
hdiutil create -volname "VibratoScope ${VERSION}" -srcfolder dist/dmg -ov -format UDZO "$DMG"
echo "OK: $DMG"
