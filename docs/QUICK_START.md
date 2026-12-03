# PhishGuard AI — Quick Start Guide

Get the full PhishGuard AI stack running locally from a fresh GitHub clone in under 5 minutes. For full details, see [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md).

## 1. Prerequisites
- **Python 3.10+** (verified on `3.13.0`; add `python.exe` to PATH on Windows)
- **Node.js 18+ & npm**
- **Models Included**: Both active runtime LightGBM models (`55f` [`3.55 MB`] & `23f` [`1.89 MB`]) plus legacy `ml_model/*.pkl` models are tracked cleanly in Git and download automatically with `git clone`.

## 2. One-Click Windows Launch (Optional)
```powershell
git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
cd Phishing-Website
.\START_APP.bat
```

## 3. Manual Two-Terminal Startup (Windows PowerShell)

### Terminal 1 — Flask ML Backend (`http://127.0.0.1:5000`)
```powershell
cd Phishing-Website
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python backend\app.py
```

### Terminal 2 — React + Vite Frontend (`http://localhost:5173`)
```powershell
cd Phishing-Website\frontend-react
copy .env.example .env
npm install
npm run dev
```

## 4. Verify in Browser
1. Open `http://localhost:5173` and confirm the green **API Online · PhishGuard Combined LightGBM** pill in the header.
2. Visit **URL Analyzer** (`/analyzer`) and test `https://www.google.com` (Case A `55f`) or `http://192.168.1.1/paypal-login` (SSRF-safe **Case B** `23f` URL fallback).
3. Inspect **Model Dashboard** (`/dashboard`), **Explainable AI** (`/explainability`), and **Feature Explorer** (`/features`).

## 5. Legacy Rollback Option
```powershell
$env:PHISHGUARD_PIPELINE_MODE="url11"
.\.venv\Scripts\python.exe backend\app.py
```
