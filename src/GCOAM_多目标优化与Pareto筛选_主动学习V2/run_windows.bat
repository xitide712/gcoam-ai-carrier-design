@echo off
setlocal
cd /d "%~dp0"
python optimize_pareto.py
if errorlevel 1 (
  echo Optimization failed. Keep this folder beside GCOAM_代理模型训练 and install requirements.
  pause
  exit /b 1
)
echo Optimization completed. See results and figures.
pause
