@echo off
title Face Match App
cd /d "%~dp0"

echo ========================================
echo          Face Match App
echo ========================================
echo.

REM Create virtual environment if it does not exist
if not exist "venv\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment...
    py -3.11 -m venv venv

    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check requirements.txt exists
if not exist "requirements.txt" (
    echo.
    echo [ERROR] requirements.txt was not found.
    echo Expected at: %~dp0requirements.txt
    pause
    exit /b 1
)

echo [SETUP] Checking Python packages...
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo [ERROR] Package installation/check failed.
    pause
    exit /b 1
)

echo.
echo [START] Starting Face Match App...
echo.

streamlit run app.py

pause