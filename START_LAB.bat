@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Perception Lab is not installed yet. Running SETUP.bat first ...
  call SETUP.bat
  if errorlevel 1 exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" app\main.py %*
