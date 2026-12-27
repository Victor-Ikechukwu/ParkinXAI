@echo off
setlocal
title Install Parkinson's pattern detection
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
echo Installing. This needs the internet and can take a few minutes.

if exist "%PY%" goto packages
where uv >nul 2>&1
if not errorlevel 1 (
  uv venv --python 3.12 .venv
) else (
  py -3.12 -m venv .venv
)
if not exist "%PY%" (
  echo.
  echo Python 3.12 was not found. Install it from https://www.python.org/downloads/ and try again.
  goto failed
)

:packages
where uv >nul 2>&1
if not errorlevel 1 (
  uv pip install --python "%PY%" -r requirements.txt
) else (
  "%PY%" -m pip install -r requirements.txt
)
if errorlevel 1 (
  echo.
  echo The installation failed. Check your internet connection and the message above.
  goto failed
)
echo.
echo Installed. Double-click run_app.bat to start the app.
pause
exit /b 0

:failed
echo.
pause
exit /b 1
