@echo off
title DocuVision
cls

echo.
echo ==============================================
echo           DocuVision is starting up
echo ==============================================
echo.

:: Check for virtual environment
if exist ".venv\Scripts\activate.bat" (
    echo ✓ Found virtual environment
    call .venv\Scripts\activate.bat >nul
) else (
    echo ℹ Using system Python
)

echo.
echo Starting server...
echo Opening interface at http://localhost:8000
timeout /t 2 /nobreak >nul
start http://localhost:8000/

echo.
echo ------------------------------------------------
echo  Server running. Press CTRL+C to stop anytime.
echo ------------------------------------------------
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-keep-alive 300

echo.
echo.
echo Server stopped. See you next time!
echo.
pause
