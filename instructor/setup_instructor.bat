@echo off
REM Optional: adds PyTorch (CPU) + Ultralytics so you can re-train the adversarial
REM patches and re-make the invisible-noise image. Participants do NOT need this.
REM Run SETUP.bat in the parent folder first. Download is about 300 MB.
setlocal
cd /d "%~dp0.."
set "UV=%cd%\.tools\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%cd%\.tools\python"
set "UV_CACHE_DIR=%cd%\.tools\cache"
if not exist "%UV%" ( echo Run SETUP.bat first. & pause & exit /b 1 )
"%UV%" pip install --python ".venv\Scripts\python.exe" torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
"%UV%" pip install --python ".venv\Scripts\python.exe" ultralytics
if errorlevel 1 goto fail
echo.
echo Instructor tools installed. See instructor\INSTRUCTOR_NOTES.md for the commands.
pause
exit /b 0
:fail
echo Install failed.
pause
exit /b 1
