import { Link } from 'react-router-dom';
import './Footer.css';

export default function Footer({ health }) {
  const modeInfo = health
    ? `Pipeline: ${health.pipeline_mode} (${health.feature_count} features) · Best Model: ${health.best_model} · ${health.models_loaded} Models Loaded`
    : 'Backend connection pending · Flask API at http://127.0.0.1:5000';

  return (
    <footer className="footer">
      <div className="footer-inner">
        <div>
          <div className="footer-title">
            PhishGuard AI — Explainable and Lightweight ML-Based Phishing Website Detection
          </div>
          <div className="footer-meta">{modeInfo}</div>
          <div className="footer-meta">
            Stack: React 18 · Vite · React Router · Axios · Recharts · Python Flask · scikit-learn ·
            XGBoost · LightGBM · SHAP
          </div>
        </div>
        <nav className="footer-links" aria-label="Footer navigation">
          <Link to="/">Home</Link>
          <Link to="/analyzer">URL Analyzer</Link>
          <Link to="/dashboard">Model Dashboard</Link>
          <Link to="/explainability">Explainable AI</Link>
          <Link to="/features">Feature Explorer</Link>
        </nav>
      </div>
    </footer>
  );
}
