@echo off
setlocal EnableDelayedExpansion
title PhishGuard AI - Flask Backend

echo.
echo  ============================================
echo   PhishGuard AI - Starting Flask ML Backend
echo  ============================================
echo.

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
cd /d "%PROJECT_DIR%"

set "VENV_PYTHON=%PROJECT_DIR%\.venv\Scripts\python.exe"
set "APP_ENTRY=%PROJECT_DIR%\backend\app.py"

if not exist "%APP_ENTRY%" (
    echo  [ERROR] Flask entry point not found at "%APP_ENTRY%".
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\.env" (
    if exist "%PROJECT_DIR%\.env.example" (
        copy /Y "%PROJECT_DIR%\.env.example" "%PROJECT_DIR%\.env" >nul
        echo  [INFO] Created .env from .env.example
    )
)

if not exist "%VENV_PYTHON%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo  [ERROR] Python 3.10+ is not installed or not on PATH.
        echo  Install Python from https://www.python.org/downloads/ and check "Add python.exe to PATH".
        pause
        exit /b 1
    )
    echo  [INFO] Virtual environment not found. Creating .venv...
    python -m venv "%PROJECT_DIR%\.venv"
    if errorlevel 1 (
        echo  [ERROR] Failed to create .venv. Ensure Python 3.10+ is installed and on PATH.
        pause
        exit /b 1
    )
)

"%VENV_PYTHON%" -c "import flask, flask_cors, joblib, numpy, shap, sklearn, xgboost, lightgbm, pandas, requests, bs4" >nul 2>&1
if errorlevel 1 (
    echo  [INFO] Installing Python dependencies from requirements.txt...
    "%VENV_PYTHON%" -m pip install -r "%PROJECT_DIR%\requirements.txt"
    if errorlevel 1 (
        echo  [ERROR] Failed to install Python dependencies.
        pause
        exit /b 1
    )
)

echo  Starting Flask server on http://127.0.0.1:5000 ...
echo.
"%VENV_PYTHON%" "%APP_ENTRY%"

if errorlevel 1 (
    echo.
    echo  [ERROR] Flask server exited unexpectedly.
    pause
    exit /b 1
)

endlocal
