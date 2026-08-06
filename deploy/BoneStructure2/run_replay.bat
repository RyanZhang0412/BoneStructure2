@echo off
REM Portable — replay pose3d JSONL. No arg = newest logs\pose3d_*.jsonl
setlocal EnableDelayedExpansion
cd /d "%~dp0"
if not exist "BoneStructure2.exe" (
  echo ERROR: BoneStructure2.exe missing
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
echo 先运行程序，按 R 开始录制，再按 R 停止；文件在本目录 logs\
goto fail

:have_file
if not exist "!REPLAY!" (
  echo ERROR: file not found: !REPLAY!
  goto fail
)
echo === Replay !REPLAY! ===
BoneStructure2.exe --replay "!REPLAY!"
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
