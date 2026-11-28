@echo off
setlocal
cd /d "%~dp0"
python train_surrogates.py
if errorlevel 1 (
  echo Training failed. Keep this folder beside GCOAM_批量仿真设计 and install requirements.
  pause
  exit /b 1
)
python calibrate_uncertainty.py
python add_xgboost.py
if errorlevel 1 (
  echo XGBoost training failed. Install requirements and try again.
  pause
  exit /b 1
)
echo Training completed. See results, models and figures.
pause
