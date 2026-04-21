@echo off
title DocuVision DEV

echo ==============================================
echo       DocuVision Development Server
echo ==============================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo Starting with live reload enabled...
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
