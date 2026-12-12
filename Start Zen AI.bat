@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
echo Making sure everything needed is installed...
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
echo Starting the API in its own window (keep it open)...
start "Zen AI API" ".venv\Scripts\python.exe" -m uvicorn api:app --port 8000
echo Starting the app...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
