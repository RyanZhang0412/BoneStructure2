@echo off
REM Replay pose3d JSONL. No arg = newest logs\pose3d_*.jsonl
setlocal EnableDelayedExpansion
set ROOT=F:\BoneStructure2
set EXEDIR=%ROOT%\build\Release
cd /d "%ROOT%"

if not exist "%EXEDIR%\BoneStructure2.exe" (
  echo ERROR: build Release first: scripts\build.bat
  goto fail
)

set "REPLAY=%~1"
if not "%REPLAY%"=="" goto have_file

if not exist "logs" mkdir logs
for /f "delims=" %%F in ('dir /b /o-d "logs\pose3d_*.jsonl" 2^>nul') do (
  set "REPLAY=logs\%%F"
  goto have_file
)
echo ERROR: logs\ 下没有 pose3d_*.jsonl
echo 先运行程序，按 R 开始录制，再按 R 停止。
echo 文件位置: %ROOT%\logs\pose3d_YYYYMMDD_HHMMSS.jsonl
goto fail

:have_file
if not exist "!REPLAY!" (
  echo ERROR: file not found: !REPLAY!
  goto fail
)
echo === Replay !REPLAY! ===
"%EXEDIR%\BoneStructure2.exe" --replay "!REPLAY!"
if errorlevel 1 (
  echo.
  echo ERROR: replay failed
  goto fail
)
goto end

:fail
echo.
pause
exit /b 1

:end
endlocal
