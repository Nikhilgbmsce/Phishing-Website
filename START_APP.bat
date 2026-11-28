@echo off
setlocal EnableDelayedExpansion
title PhishGuard AI - Full Stack Launcher

echo.
echo  =================================================
echo   PhishGuard AI - Launching Backend and Frontend
echo  =================================================
echo.

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
cd /d "%PROJECT_DIR%"

if not exist "%PROJECT_DIR%\START_BACKEND.bat" (
    echo  [ERROR] START_BACKEND.bat not found in "%PROJECT_DIR%".
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\START_FRONTEND.bat" (
    echo  [ERROR] START_FRONTEND.bat not found in "%PROJECT_DIR%".
    pause
    exit /b 1
)

echo  [1/2] Launching Flask ML Backend in a new terminal...
start "PhishGuard AI - Backend" cmd /k ""%PROJECT_DIR%\START_BACKEND.bat""

timeout /t 3 /nobreak >nul

echo  [2/2] Launching React + Vite Frontend in a new terminal...
start "PhishGuard AI - Frontend" cmd /k ""%PROJECT_DIR%\START_FRONTEND.bat""

timeout /t 4 /nobreak >nul

echo  Opening PhishGuard AI in your browser: http://localhost:5173
start "" "http://localhost:5173"

echo.
echo  Both servers are launching. Keep the Backend and Frontend windows open.
echo.
endlocal
