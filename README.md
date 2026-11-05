# PhishGuard AI - Phishing Detection

A machine learning web app to detect phishing URLs.

## Tech Stack
- **Backend**: Flask (Python)
- **ML**: scikit-learn, XGBoost, LightGBM, SHAP
- **Frontend**: HTML/CSS/JS

## Project Structure
```
phishing_detection/
├── backend/app.py          # Flask API
├── frontend/prototype.html # UI
├── ml_model/               # Trained model files
├── ml_training/            # Training scripts
├── requirements.txt
└── Procfile
```

## API Endpoints
- `GET /`         - Frontend UI
- `GET /health`   - Health check
- `POST /predict` - Phishing prediction + SHAP explanation
