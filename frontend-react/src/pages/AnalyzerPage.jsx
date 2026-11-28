import { Link } from 'react-router-dom';
import {
  Search,
  Link2,
  RotateCcw,
  Loader2,
  ShieldAlert,
  Info,
  Brain,
  Target,
} from 'lucide-react';
import { ErrorCard } from '../components/ApiStatusBanner';
import ProbabilityGauge from '../components/ProbabilityGauge';
import FeatureSignalsGrid from '../components/FeatureSignalsGrid';
import ModelVotesList from '../components/ModelVotesList';
import ShapChart from '../components/ShapChart';
import { usePrediction } from '../context/PredictionContext';
import '../styles/phase2.css';

const EXAMPLE_URLS = [
  { label: 'google.com ✓', url: 'https://www.google.com', risk: false },
  { label: 'github.com ✓', url: 'https://www.github.com', risk: false },
  { label: 'example.com ✓', url: 'https://example.com', risk: false },
  { label: 'Typosquat ⚠', url: 'http://secure-paypa1.tk/verify', risk: true },
  { label: 'IP-based ⚠', url: 'http://192.168.1.1/paypal-login', risk: true },
  { label: 'Shortened ⚠', url: 'http://bit.ly/3xKr9w-bank', risk: true },
];

export default function AnalyzerPage({ health, healthError, onRetryHealth }) {
  const {
    urlInput,
    setUrlInput,
    latestUrl,
    latestResult,
    analyzing,
    analysisError,
    runAnalysis,
    clearPrediction,
  } = usePrediction();

  const handleSubmit = (e) => {
    e.preventDefault();
    runAnalysis(urlInput);
  };

  const handleExampleClick = (exampleUrl) => {
    setUrlInput(exampleUrl);
    runAnalysis(exampleUrl);
  };

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <Search size={14} aria-hidden="true" />
          <span>Live Inference · POST /predict</span>
        </div>
        <h1 className="page-title">
          URL <span>Analyzer</span>
        </h1>
        <p className="page-subtitle">
          Extract {health?.feature_count ?? 11} live URL features on the Flask backend, execute all{' '}
          {health?.models_loaded ?? 8} trained models, and inspect real-time SHAP explanations.
        </p>
      </div>

      {healthError && (
        <div style={{ marginBottom: '20px' }}>
          <ErrorCard
            title="Flask Backend Offline"
            message={healthError}
            onRetry={onRetryHealth}
          />
        </div>
      )}

      {/* URL INPUT SECTION */}
      <section className="saas-card analyzer-hero-card" style={{ marginBottom: '24px' }}>
        <div className="card-heading">
          <Link2 size={15} aria-hidden="true" />
          <span>Target URL Inspection</span>
        </div>

        <form className="analyzer-form" onSubmit={handleSubmit} noValidate>
          <div className="search-input-wrap">
            <Link2 size={16} className="search-input-icon" aria-hidden="true" />
            <input
              type="url"
              className="search-input"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="Enter http:// or https:// URL to analyze..."
              aria-label="Website URL to analyze"
            />
          </div>

          <div className="analyzer-btn-group">
            <button type="submit" className="btn-primary" disabled={analyzing}>
              {analyzing ? (
                <>
                  <Loader2 size={16} className="spin" aria-hidden="true" />
                  <span>Analyzing...</span>
                </>
              ) : (
                <>
                  <Search size={16} aria-hidden="true" />
                  <span>Analyze URL</span>
                </>
              )}
            </button>

            <button
              type="button"
              className="btn-secondary"
              onClick={clearPrediction}
              disabled={analyzing}
            >
              <RotateCcw size={15} aria-hidden="true" />
              <span>Clear</span>
            </button>
          </div>
        </form>

        <div className="example-chips">
          <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Sample URLs:</span>
          {EXAMPLE_URLS.map((item) => (
            <button
              key={item.url}
              type="button"
              disabled={analyzing}
              className={`example-chip ${item.risk ? 'risk' : ''}`}
              onClick={() => handleExampleClick(item.url)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </section>

      {/* LOADING / ERROR / EMPTY STATES */}
      {analyzing && (
        <div className="saas-card" style={{ marginBottom: '24px' }} role="status" aria-live="polite">
          <div className="state-row" style={{ color: 'var(--cyan)' }}>
            <Loader2 size={18} className="spin" aria-hidden="true" />
            <span>
              Extracting URL features and running {health?.models_loaded ?? 8} models + SHAP...
            </span>
          </div>
        </div>
      )}

      {analysisError && !analyzing && (
        <div style={{ marginBottom: '24px' }}>
          <ErrorCard
            title="Validation or Prediction Error"
            message={analysisError}
            onRetry={() => runAnalysis(urlInput)}
          />
        </div>
      )}

      {!latestResult && !analyzing && !analysisError && (
        <div className="saas-card">
          <div className="state-row" style={{ color: 'var(--text-secondary)' }}>
            <Info size={18} color="var(--cyan)" aria-hidden="true" />
            <span>
              Enter an HTTP/HTTPS URL above or select a sample URL to run real ML inference.
            </span>
          </div>
        </div>
      )}

      {/* SEPARATED PREDICTION RESULTS & MODEL EXPLANATIONS */}
      {latestResult && !analyzing && (
        <div className="analyzer-sections">
          {/* ANALYZED TARGET SUMMARY */}
          <div className="highlight-banner" style={{ marginBottom: 0 }}>
            <div style={{ minWidth: 0 }}>
              <div className="tag teal" style={{ marginBottom: '6px' }}>
                Analyzed URL · {latestResult.pipeline_mode} ({latestResult.feature_count} URL
                features)
              </div>
              <div
                className="mono"
                style={{ fontSize: '14px', fontWeight: 700, overflowWrap: 'anywhere' }}
              >
                {latestUrl}
              </div>
            </div>
            <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>
              Headline verdict from CV-selected <strong>{latestResult.best_model}</strong> ·{' '}
              <Link to="/explainability" style={{ color: 'var(--cyan)', textDecoration: 'underline' }}>
                Open full SHAP view
              </Link>
            </div>
          </div>

          {/* SECTION 1: PREDICTION RESULTS */}
          <section aria-label="Prediction results">
            <div className="section-divider-label">
              <Target size={14} aria-hidden="true" />
              <span>Prediction Results</span>
            </div>

            <div className="analyzer-grid">
              <ProbabilityGauge
                phishingProbability={latestResult.phishing_probability}
                label={latestResult.label}
                bestModel={latestResult.best_model}
              />

              <ModelVotesList modelVotes={latestResult.model_votes} />
            </div>
          </section>

          {/* SECTION 2: MODEL EXPLANATIONS & FEATURE SIGNALS */}
          <section aria-label="Model explanations and feature signals">
            <div className="section-divider-label">
              <Brain size={14} aria-hidden="true" />
              <span>Model Explanations &amp; Feature Signals</span>
            </div>

            <div className="analyzer-grid">
              <FeatureSignalsGrid
                featureDetails={latestResult.feature_details}
                extractionSummary={latestResult.extraction_summary}
              />

              <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', minWidth: 0 }}>
                <ShapChart
                  shapValues={latestResult.shap_values}
                  baseValue={latestResult.base_value}
                  shapModel={latestResult.shap_model}
                />

                <div className="saas-card">
                  <div className="card-heading">
                    <ShieldAlert size={15} aria-hidden="true" />
                    <span>Explainability &amp; Pipeline Scope</span>
                  </div>
                  <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
                    Live analysis extracts {latestResult.feature_count} URL-based features (
                    <span className="mono">{latestResult.pipeline_mode}</span>). The remaining 19 UCI
                    features require external webpage HTML, WHOIS, DNS, or traffic data and are not
                    evaluated on URL-only scans.
                  </p>
                  <Link to="/explainability" className="btn-secondary">
                    <Brain size={15} aria-hidden="true" />
                    <span>Open Full SHAP Breakdown</span>
                  </Link>
                </div>
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
