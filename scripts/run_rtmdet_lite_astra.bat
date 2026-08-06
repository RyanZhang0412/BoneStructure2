@echo off
REM Astra+ single: RTMDet-nano + RTMPose-t (center X-band)
setlocal
set EXEDIR=F:\BoneStructure2\build\Release
set ROOT=F:\BoneStructure2
if not exist "%EXEDIR%\BoneStructure2.exe" (
  echo ERROR: build Release first: scripts\build.bat
  goto fail
)
if not exist "%ROOT%\models\rtmdet_nano_person_320.onnx" (
  echo ERROR: missing models\rtmdet_nano_person_320.onnx
  goto fail
)
cd /d "%ROOT%"
echo === BoneStructure2 [Astra+ RTMDet SINGLE] ===
"%EXEDIR%\BoneStructure2.exe" config\app_rtmdet_lite_astra.json
set ERR=%ERRORLEVEL%
if not "%ERR%"=="0" goto fail
goto end

:fail
echo.
pause
exit /b 1

:end
endlocal
