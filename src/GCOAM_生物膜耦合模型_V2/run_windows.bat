@echo off
setlocal
cd /d "%~dp0"
python run_biofilm_coupled_v2.py
if errorlevel 1 (
  echo Run failed. Install dependencies with: pip install -r requirements.txt
  pause
  exit /b 1
)
echo Run completed. See results and figures.
pause
