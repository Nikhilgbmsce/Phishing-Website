@echo off
title PhishGuard AI - Starting...
echo.
echo  ============================================
echo   PhishGuard AI - Starting Server...
echo  ============================================
echo.

cd /d C:\Users\88nin\OneDrive\Documents\phishing_detection

echo  Installing dependencies (if missing)...
pip install flask joblib numpy shap scikit-learn xgboost lightgbm --quiet

echo.
echo  Starting Flask server...
echo.
echo  Open your browser at: http://127.0.0.1:5000
echo.

start "" "http://127.0.0.1:5000"

python backend\app.py

pause
