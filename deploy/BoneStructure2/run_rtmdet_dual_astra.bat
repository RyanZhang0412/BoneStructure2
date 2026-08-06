@echo off
REM Portable — Astra+ dual: RTMDet-nano + RTMPose-t
setlocal
cd /d "%~dp0"
if not exist "BoneStructure2.exe" (
  echo ERROR: BoneStructure2.exe missing
  goto fail
)
if not exist "OpenNI2.dll" (
  echo ERROR: OpenNI2.dll missing
  goto fail
)
if not exist "models\rtmdet_nano_person_320.onnx" (
  echo ERROR: models\rtmdet_nano_person_320.onnx missing
  goto fail
)
echo === BoneStructure2 [Astra+ RTMDet DUAL] ===
BoneStructure2.exe config\app_rtmdet_dual_astra.json
if errorlevel 1 goto fail
goto end

:fail
echo.
pause
exit /b 1

:end
endlocal
