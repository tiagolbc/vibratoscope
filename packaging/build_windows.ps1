# Build VibratoScope for Windows and its NSIS installer. Author: Tiago Lima Bicalho Cruz.
# Run from the repository root in PowerShell with Python 3.11 and NSIS installed:
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python -m pip install -r requirements.txt pyinstaller
python tests\validation_suite.py
python tests\validation_audit_2_1.py
python -m PyInstaller --noconfirm --clean packaging\vibratoscope_windows.spec
& "dist\VibratoScope\VibratoScope.exe" --selftest "$env:TEMP\vibratoscope_selftest.json" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Self-test failed" }
Get-Content "$env:TEMP\vibratoscope_selftest.json"
$makensis = "C:\Program Files (x86)\NSIS\makensis.exe"
& $makensis installer\VibratoScope_Installer.nsi
Write-Host "OK: dist\VibratoScope_2.1.0_Setup.exe"
