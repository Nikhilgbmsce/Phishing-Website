@echo off
setlocal EnableDelayedExpansion
title PhishGuard AI - React Frontend

echo.
echo  =============================================
echo   PhishGuard AI - Starting React + Vite UI
echo  =============================================
echo.

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "FRONTEND_DIR=%PROJECT_DIR%\frontend-react"

if not exist "%FRONTEND_DIR%\package.json" (
    echo  [ERROR] React frontend not found at "%FRONTEND_DIR%".
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Node.js / npm is not installed or not on PATH.
    echo  Install Node.js LTS from https://nodejs.org/ and try again.
    pause
    exit /b 1
)

cd /d "%FRONTEND_DIR%"

if not exist "%FRONTEND_DIR%\.env" (
    if exist "%FRONTEND_DIR%\.env.example" (
        copy /Y "%FRONTEND_DIR%\.env.example" "%FRONTEND_DIR%\.env" >nul
        echo  [INFO] Created .env from .env.example
    )
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo  [INFO] Installing React npm dependencies...
    call npm install
    if errorlevel 1 (
        echo  [ERROR] npm install failed.
        pause
        exit /b 1
    )
)

echo  Starting Vite dev server on http://localhost:5173 ...
echo.
call npm run dev

if errorlevel 1 (
    echo.
    echo  [ERROR] Vite dev server exited unexpectedly.
    pause
    exit /b 1
)

endlocal
