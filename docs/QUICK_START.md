# PhishGuard AI — Quick Start Guide

Get the full PhishGuard AI stack running locally in two terminals in under 5 minutes. For full background, see [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md).

## 1. Prerequisites
- **Python 3.10+** (verified on `3.13.0`)
- **Node.js 18+ & npm**
- Frozen model files present locally in `ml_model/` and `combined_ml/models/` (not stored in Git).

## 2. Two-Terminal Startup (Windows PowerShell)

### Terminal 1 — Flask ML Backend (`http://127.0.0.1:5000`)
```powershell
cd phishing_detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python backend\app.py
```

### Terminal 2 — React + Vite Frontend (`http://localhost:5173`)
```powershell
cd phishing_detection\frontend-react
copy .env.example .env
npm install
npm run dev
```

*(On Windows, double-clicking or running `.\START_APP.bat` automates both terminals.)*

## 3. First Checks in Your Browser
1. Visit `http://localhost:5173` and verify the green **API Online · PhishGuard Combined LightGBM** pill in the navbar.
2. Open **URL Analyzer** (`/analyzer`) and test `https://www.google.com` or `http://192.168.1.1/paypal-login` (triggers SSRF-safe **Case B** 23-feature URL fallback).
3. Switch cleanly to **Model Dashboard** (`/dashboard`), **Explainable AI** (`/explainability`), and **Feature Explorer** (`/features`).

## 4. Rollback Mode
To revert temporarily to the preserved 11-feature UCI model:
```powershell
$env:PHISHGUARD_PIPELINE_MODE="url11"
.\.venv\Scripts\python.exe backend\app.py
```
