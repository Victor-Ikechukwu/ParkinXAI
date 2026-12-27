@echo off
setlocal
title Parkinson's pattern detection
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PORT=8517"

if not exist "%PY%" goto no_install
"%PY%" -c "import streamlit, onnxruntime, cv2, pandas, PIL, nibabel, SimpleITK" >nul 2>&1
if errorlevel 1 goto no_install
for %%F in (app.py pd_core.py models\mobilenet_v2_features.onnx models\spiral.npz models\wave.npz models\voice.json models\mri.npz models\mri_scan.npz models\mri_template.npz mri_core.py models\metrics.json samples\voice_samples.csv) do if not exist "%%F" (
  echo.
  echo The app cannot start because this file is missing:
  echo   %~dp0%%F
  echo Restore it from your copy of the project, then try again.
  goto failed
)

"%PY%" -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1',%PORT%))==0)"
if errorlevel 1 goto in_use

echo.
echo Starting the app at http://localhost:%PORT%
echo Your browser will open by itself. Keep this window open while you use the app.
echo To stop the app, close this window or press Ctrl+C.
echo.
"%PY%" -m streamlit run app.py --server.address localhost --server.port %PORT% --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 (
  echo.
  echo The app stopped with an error. See the message above.
  goto failed
)
exit /b 0

:in_use
echo.
echo Port %PORT% is already in use, so the app is probably already running.
echo Opening http://localhost:%PORT%
echo If another program opens instead, close that program and try again.
start "" "http://localhost:%PORT%"
timeout /t 8 >nul 2>&1
exit /b 0

:no_install
echo.
echo The app is not installed yet, or its installation is damaged.
echo Double-click setup.bat in this folder, wait for it to finish, then try again.

:failed
echo.
pause
exit /b 1
