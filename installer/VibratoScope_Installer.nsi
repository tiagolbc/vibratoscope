; VibratoScope 2.1.0 - NSIS installer (user-level installation)
; Author: Tiago Lima Bicalho Cruz
; Build from the repository root after PyInstaller:
;   "C:\Program Files (x86)\NSIS\makensis.exe" installer\VibratoScope_Installer.nsi
; Requires dist\VibratoScope (packaging\vibratoscope_windows.spec, one-folder build).

Unicode true
!include "MUI2.nsh"
!include "x64.nsh"

!define APPNAME "VibratoScope"
!define APPVER "2.1.0"
!define COMPANY "Tiago Lima Bicalho Cruz"
!define EXENAME "VibratoScope.exe"
!define SRCDIR "..\dist\VibratoScope"
!define UNINSTKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VibratoScope"

Name "${APPNAME} ${APPVER}"
OutFile "..\dist\VibratoScope_${APPVER}_Setup.exe"
InstallDir "$LOCALAPPDATA\VibratoScope"
InstallDirRegKey HKCU "Software\VibratoScope" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
BrandingText "${APPNAME} ${APPVER}"

VIProductVersion "2.1.0.0"
VIAddVersionKey "ProductName" "${APPNAME}"
VIAddVersionKey "ProductVersion" "${APPVER}"
VIAddVersionKey "FileVersion" "${APPVER}"
VIAddVersionKey "CompanyName" "${COMPANY}"
VIAddVersionKey "LegalCopyright" "Copyright 2025-2026 ${COMPANY}. MIT License"
VIAddVersionKey "FileDescription" "${APPNAME} installer"

!define MUI_ICON "..\logo.ico"
!define MUI_UNICON "..\logo.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\${EXENAME}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "EULA.txt"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "PortugueseBR"

LangString SecApp ${LANG_ENGLISH} "VibratoScope (required)"
LangString SecApp ${LANG_PORTUGUESEBR} "VibratoScope (obrigatório)"
LangString SecDesk ${LANG_ENGLISH} "Desktop shortcut"
LangString SecDesk ${LANG_PORTUGUESEBR} "Atalho na área de trabalho"
LangString ManEN ${LANG_ENGLISH} "Manual (English)"
LangString ManEN ${LANG_PORTUGUESEBR} "Manual (inglês)"
LangString ManPT ${LANG_ENGLISH} "Manual (Portuguese)"
LangString ManPT ${LANG_PORTUGUESEBR} "Manual (português)"
LangString Uninst ${LANG_ENGLISH} "Uninstall VibratoScope"
LangString Uninst ${LANG_PORTUGUESEBR} "Desinstalar VibratoScope"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "VibratoScope requires 64-bit Windows."
    Abort
  ${EndIf}
  !insertmacro MUI_LANGDLL_DISPLAY
FunctionEnd

Section "!$(SecApp)" SEC_APP
  SectionIn RO
  SetOutPath "$INSTDIR"
  ; remove files of a previous version (2.0.x was a single executable)
  RMDir /r "$INSTDIR\_internal"
  Delete "$INSTDIR\logo.png"
  Delete "$INSTDIR\version.txt"
  File /r "${SRCDIR}\*.*"
  File "EULA.txt"
  File "..\LICENSE"
  File "..\CORRECTIONS_2_1_0.md"
  File "..\VibratoScope_Manual_EN_PySide6.pdf"
  File "..\VibratoScope_Manual_PTBR_PySide6.pdf"
  WriteRegStr HKCU "Software\VibratoScope" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\${APPNAME}"
  CreateShortCut "$SMPROGRAMS\${APPNAME}\${APPNAME}.lnk" "$INSTDIR\${EXENAME}" "" "$INSTDIR\${EXENAME}" 0
  CreateShortCut "$SMPROGRAMS\${APPNAME}\$(ManEN).lnk" "$INSTDIR\VibratoScope_Manual_EN_PySide6.pdf"
  CreateShortCut "$SMPROGRAMS\${APPNAME}\$(ManPT).lnk" "$INSTDIR\VibratoScope_Manual_PTBR_PySide6.pdf"
  CreateShortCut "$SMPROGRAMS\${APPNAME}\$(Uninst).lnk" "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "${UNINSTKEY}" "DisplayName" "${APPNAME} ${APPVER}"
  WriteRegStr HKCU "${UNINSTKEY}" "DisplayVersion" "${APPVER}"
  WriteRegStr HKCU "${UNINSTKEY}" "Publisher" "${COMPANY}"
  WriteRegStr HKCU "${UNINSTKEY}" "DisplayIcon" "$INSTDIR\${EXENAME}"
  WriteRegStr HKCU "${UNINSTKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${UNINSTKEY}" "URLInfoAbout" "https://github.com/tiagolbc/vibratoscope"
  WriteRegDWORD HKCU "${UNINSTKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTKEY}" "NoRepair" 1
SectionEnd

Section "$(SecDesk)" SEC_DESK
  CreateShortCut "$DESKTOP\${APPNAME}.lnk" "$INSTDIR\${EXENAME}" "" "$INSTDIR\${EXENAME}" 0
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\${APPNAME}.lnk"
  RMDir /r "$SMPROGRAMS\${APPNAME}"
  RMDir /r "$INSTDIR\_internal"
  Delete "$INSTDIR\${EXENAME}"
  Delete "$INSTDIR\EULA.txt"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\CORRECTIONS_2_1_0.md"
  Delete "$INSTDIR\VibratoScope_Manual_EN_PySide6.pdf"
  Delete "$INSTDIR\VibratoScope_Manual_PTBR_PySide6.pdf"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINSTKEY}"
  DeleteRegKey HKCU "Software\VibratoScope"
  ; analysis results saved by the user are kept
SectionEnd
