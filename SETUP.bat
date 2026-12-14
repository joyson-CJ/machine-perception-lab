@echo off
REM ==========================================================================
REM  Perception Lab - one-time setup (Windows, no GPU, needs internet once)
REM  Installs a private copy of Python + libraries inside this folder.
REM  Nothing is installed system-wide; delete the folder to uninstall.
REM ==========================================================================
setlocal
cd /d "%~dp0"
title Perception Lab setup
set "UV=%~dp0.tools\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%~dp0.tools\python"
set "UV_CACHE_DIR=%~dp0.tools\cache"
set "UV_NO_CONFIG=1"
set "UV_PYTHON_PREFERENCE=only-managed"

echo.
echo [1/4] Getting the uv package manager ...
if exist "%UV%" goto have_uv
if not exist ".tools" mkdir ".tools"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol='Tls12';" ^
  "Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '.tools\uv.zip';" ^
  "Expand-Archive -Force '.tools\uv.zip' '.tools'; Remove-Item '.tools\uv.zip'"
if not exist "%UV%" goto fail
:have_uv

echo [2/4] Installing Python 3.11 (private copy) ...
"%UV%" venv --python 3.11 --allow-existing .venv
if errorlevel 1 goto fail

echo [3/4] Installing libraries (about 150 MB download) ...
"%UV%" pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto fail

echo [4/4] Checking that everything works ...
".venv\Scripts\python.exe" app\selftest.py
if errorlevel 1 goto fail

echo.
echo ==========================================================
echo  Setup complete. Double-click START_LAB.bat to begin.
echo ==========================================================
pause
exit /b 0

:fail
echo.
echo  *** Setup failed. Check your internet connection and run SETUP.bat again. ***
echo  If it keeps failing, show this window to the instructor.
pause
exit /b 1
