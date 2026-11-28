@echo off
setlocal
cd /d "%~dp0"
python run_batch_design.py
if errorlevel 1 (
  echo Run failed. Keep this folder beside GCOAM_生物膜耦合模型_V2 and install requirements.
  pause
  exit /b 1
)
echo Batch simulation completed.
pause
