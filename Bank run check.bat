@echo off
cd /d "%~dp0"
if not exist "models\final_model.joblib" (
    echo Run "Train model.bat" first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" bank_run_check.py
pause
