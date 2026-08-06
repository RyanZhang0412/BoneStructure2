@echo off
REM Offline smoke test: run pose only on a single image.
setlocal
set ROOT=F:\BoneStructure2
cd /d "%ROOT%"
"%ROOT%\build\Release\BoneStructure2.exe" config\app_rtmdet_lite_astra.json --offline %1
endlocal
