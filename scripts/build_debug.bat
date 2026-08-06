@echo off
REM Build Debug.
setlocal
set ROOT=F:\BoneStructure2
set BUILD=%ROOT%\build

cmake --build "%BUILD%" --config Debug -- /m
if errorlevel 1 exit /b 1
echo === DEBUG BUILD OK ===

copy /Y "F:\third_party\opencv\opencv\build\x64\vc16\bin\opencv_world4120.dll" "%BUILD%\Debug\" >nul 2>&1
copy /Y "F:\third_party\onnxruntime-win-x64-1.19.2\lib\onnxruntime.dll" "%BUILD%\Debug\" >nul 2>&1

endlocal
