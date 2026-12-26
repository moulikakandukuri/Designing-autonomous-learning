@echo off
title Autonomous Learning Agent - Server
echo ============================================
echo   AUTONOMOUS LEARNING AGENT (Batch-13)
echo ============================================
echo Starting FastAPI backend + Web UI at http://127.0.0.1:8000
echo API Docs available at http://127.0.0.1:8000/docs
echo Press Ctrl+C to stop the server.
echo.
"%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause

