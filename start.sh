#!/bin/sh
# Starts the API in the background, then the app in front (the app waits until the API is ready).
python -m uvicorn api:app --host 127.0.0.1 --port 8000 &
exec python -m streamlit run app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true \
    --browser.gatherUsageStats false
