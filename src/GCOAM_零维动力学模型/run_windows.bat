@echo off
setlocal
cd /d "%~dp0"
python run_zero_dimensional_model.py
if errorlevel 1 (
  echo.
  echo Model run failed. Confirm that Python 3 is installed and available on PATH.
  pause
  exit /b 1
)
echo.
echo Model run completed. See the results and figures folders.
pause
