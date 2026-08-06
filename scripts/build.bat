@echo off
REM Configure BoneStructure2 with VS2022 x64 (Astra+ / OpenNI2).
setlocal
set ROOT=F:\BoneStructure2
set BUILD=%ROOT%\build

if exist "%BUILD%" rmdir /s /q "%BUILD%"

cmake -B "%BUILD%" -S "%ROOT%" ^
    -G "Visual Studio 17 2022" -A x64 ^
    -DBS2_OPENNI2_DIR="F:/Orbbec/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk" ^
    -DONNXRUNTIME_DIR="F:/third_party/onnxruntime-win-x64-1.19.2" ^
    -DOpenCV_DIR="F:/third_party/opencv/opencv/build"

if errorlevel 1 (
  echo.
  echo === CMAKE CONFIGURE FAILED ===
  exit /b 1
)

echo.
echo === CONFIGURE OK, BUILDING (Release) ===
cmake --build "%BUILD%" --config Release -- /m

if errorlevel 1 (
  echo.
  echo === BUILD FAILED ===
  exit /b 1
)

echo.
echo === BUILD OK ===
dir /b "%BUILD%\Release\BoneStructure2.exe"
endlocal
