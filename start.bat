@echo off
title Folio - Book Recommendation Chatbot
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist ".env" (
    echo [WARN] .env file not found. Copy .env.example to .env and add your LLM_API_KEY.
)

if not exist "data\vectors.npy" (
    echo [ERROR] Vector index data\vectors.npy not found. Run scripts\build_index.py first.
    pause
    exit /b 1
)

echo Starting Folio on http://127.0.0.1:8000 ...
echo Keep this window open while using the app. Press Ctrl+C to stop.
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
