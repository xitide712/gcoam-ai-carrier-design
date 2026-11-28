@echo off
setlocal
cd /d "%~dp0"
python run_2d_reaction_diffusion.py
if errorlevel 1 (
  echo.
  echo Run failed. Install dependencies with: pip install -r requirements.txt
  pause
  exit /b 1
)
echo.
echo Run completed. See the results and figures folders.
pause
