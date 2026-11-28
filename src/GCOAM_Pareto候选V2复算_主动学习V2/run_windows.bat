@echo off
setlocal
cd /d "%~dp0"
python run_pareto_v2_revalidation.py
if errorlevel 1 (
  echo Pareto V2 revalidation failed. Check README and logs.
  pause
  exit /b 1
)
echo Pareto V2 revalidation completed.
pause
