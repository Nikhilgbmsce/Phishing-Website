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
  Globe,
  CheckCircle2,
  AlertTriangle,
  CircleDashed,
} from 'lucide-react';
import { ErrorCard } from '../components/ApiStatusBanner';
import ProbabilityGauge from '../components/ProbabilityGauge';
import FeatureSignalsGrid from '../components/FeatureSignalsGrid';
import ModelVotesList from '../components/ModelVotesList';
import ShapChart from '../components/ShapChart';
import WebsiteHtmlAnalysis from '../components/WebsiteHtmlAnalysis';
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
    websiteAnalysis,
    websiteAnalysisError,
    analysisSteps,
    analyzing,
    analysisError,
    runAnalysis,
    clearPrediction,
  } = usePrediction();

  const renderStepIcon = (status) => {
    if (status === 'active') return <Loader2 size={14} className="spin" aria-hidden="true" />;
    if (status === 'done') return <CheckCircle2 size={14} aria-hidden="true" />;
    if (status === 'blocked' || status === 'failed') {
      return <AlertTriangle size={14} aria-hidden="true" />;
    }
    return <CircleDashed size={14} aria-hidden="true" />;
  };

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
          <span>Live Inference · POST /predict &amp; /analyze-website</span>
        </div>
        <h1 className="page-title">
          URL <span>Analyzer</span>
        </h1>
        <p className="page-subtitle">
          Extract {health?.feature_count ?? 11} live URL features across{' '}
          {health?.models_loaded ?? 8} trained ML models with SHAP explanations, plus SSRF-safe
          live webpage HTML structure inspection.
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

      {/* ANALYSIS PIPELINE STEPS + LOADING / ERROR / EMPTY STATES */}
      {analysisSteps.length > 0 && (analyzing || latestResult || analysisError) && (
        <section
          className="saas-card"
          style={{ marginBottom: '22px' }}
          role={analyzing ? 'status' : undefined}
          aria-live={analyzing ? 'polite' : undefined}
          aria-label="Analysis workflow progress"
        >
          <div className="card-heading" style={{ marginBottom: '12px' }}>
            <Globe size={15} aria-hidden="true" />
            <span>
              {analyzing ? 'Live Hybrid Analysis in Progress' : 'Completed Analysis Pipeline'}
            </span>
          </div>
          <div className="analysis-steps-grid">
            {analysisSteps.map((step, idx) => (
              <div key={step.id} className={`analysis-step-pill ${step.status}`}>
                <span className="analysis-step-num">{idx + 1}</span>
                {renderStepIcon(step.status)}
                <span className="analysis-step-label">{step.label}</span>
              </div>
            ))}
          </div>
        </section>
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
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '6px' }}>
                <span className="tag teal">
                  {latestResult.analysis_mode === 'combined_url_html'
                    ? `Combined URL + HTML (${latestResult.feature_count} features)`
                    : latestResult.analysis_mode === 'incomplete_dom_fallback'
                    ? `Incomplete DOM Fallback (${latestResult.feature_count} URL features)`
                    : latestResult.analysis_mode === 'url_only_fallback'
                    ? `URL-Only Fallback (${latestResult.feature_count} features)`
                    : `${latestResult.pipeline_mode} (${latestResult.feature_count} features)`}
                </span>
                <span className="tag cyan">
                  HTML: {latestResult.html_available ? 'Inspected' : 'Unavailable'}
                </span>
                {latestResult.model_version && (
                  <span className="tag">{latestResult.model_version}</span>
                )}
              </div>
              <div
                className="mono"
                style={{ fontSize: '14px', fontWeight: 700, overflowWrap: 'anywhere' }}
              >
                {latestUrl}
              </div>
            </div>
            <div style={{ fontSize: '12.5px', color: 'var(--text-secondary)' }}>
              Model: <strong>{latestResult.model_name || latestResult.best_model}</strong> ·
              Threshold{' '}
              <span className="mono">
                {typeof latestResult.threshold === 'number'
                  ? `${(latestResult.threshold * 100).toFixed(0)}%`
                  : '50%'}
              </span>{' '}
              ·{' '}
              <Link to="/explainability" style={{ color: 'var(--cyan)', textDecoration: 'underline' }}>
                Open full SHAP view
              </Link>
            </div>
          </div>

          {(latestResult.uncertain_incomplete_dom ||
            latestResult.analysis_mode !== 'combined_url_html' ||
            latestResult.uncertainty_status === 'low_confidence_margin') &&
            latestResult.uncertainty_reason && (
              <div
                role="status"
                style={{
                  padding: '12px 16px',
                  borderRadius: 'var(--radius-sm)',
                  background: latestResult.uncertain_incomplete_dom
                    ? 'rgba(255, 165, 2, 0.12)'
                    : 'rgba(6, 182, 212, 0.08)',
                  border: latestResult.uncertain_incomplete_dom
                    ? '1px solid rgba(255, 165, 2, 0.45)'
                    : '1px solid rgba(6, 182, 212, 0.3)',
                  display: 'flex',
                  gap: '10px',
                  alignItems: 'flex-start',
                  fontSize: '13px',
                }}
              >
                <AlertTriangle
                  size={17}
                  color={latestResult.uncertain_incomplete_dom ? '#ffa502' : '#06b6d4'}
                  style={{ flexShrink: 0, marginTop: '2px' }}
                  aria-hidden="true"
                />
                <div>
                  <strong style={{ display: 'block', marginBottom: '2px' }}>
                    {latestResult.uncertain_incomplete_dom
                      ? 'Uncertain / Incomplete DOM Notice'
                      : latestResult.analysis_mode === 'url_only_fallback'
                      ? 'URL-Only Fallback Active'
                      : 'Low Confidence Margin Notice'}
                  </strong>
                  <span style={{ color: 'var(--text-secondary)' }}>
                    {latestResult.uncertainty_reason}
                  </span>
                </div>
              </div>
            )}

          {/* SECTION 1: PREDICTION RESULTS */}
          <section aria-label="Prediction results">
            <div className="section-divider-label">
              <Target size={14} aria-hidden="true" />
              <span>Prediction Results</span>
            </div>

            <div className="analyzer-grid">
              <ProbabilityGauge
                phishingProbability={latestResult.phishing_probability}
                legitimateProbability={latestResult.legitimate_probability}
                label={latestResult.predicted_class ?? latestResult.label}
                bestModel={latestResult.model_name || latestResult.best_model}
                threshold={latestResult.threshold}
                uncertainIncompleteDom={latestResult.uncertain_incomplete_dom}
                analysisMode={latestResult.analysis_mode}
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
                pipelineMode={latestResult.pipeline_mode}
              />

              <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', minWidth: 0 }}>
                <ShapChart
                  shapValues={latestResult.shap_values}
                  baseValue={latestResult.base_value}
                  shapModel={latestResult.shap_model}
                  shapStatus={latestResult.shap_explanation_status}
                />

                <div className="saas-card">
                  <div className="card-heading">
                    <ShieldAlert size={15} aria-hidden="true" />
                    <span>Explainability &amp; Pipeline Scope</span>
                  </div>
                  <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
                    {latestResult.analysis_mode === 'combined_url_html' ? (
                      <>
                        Scored with the <strong>55-feature Combined LightGBM model</strong> combining
                        23 URL/domain lexical features with 32 static HTML, redirect, and content
                        signals extracted safely without executing JavaScript.
                      </>
                    ) : (
                      <>
                        Scored with the{' '}
                        <strong>
                          {latestResult.feature_count}-feature{' '}
                          {latestResult.feature_set || latestResult.pipeline_mode}
                        </strong>{' '}
                        pipeline because full webpage HTML DOM structure was unavailable or
                        incomplete.
                      </>
                    )}
                  </p>
                  <Link to="/explainability" className="btn-secondary">
                    <Brain size={15} aria-hidden="true" />
                    <span>Open Full SHAP Breakdown</span>
                  </Link>
                </div>
              </div>
            </div>
          </section>

          {/* SECTION 3: WEBSITE HTML ANALYSIS */}
          <section aria-label="Website HTML analysis">
            <div className="section-divider-label">
              <Globe size={14} aria-hidden="true" />
              <span>Website HTML Analysis</span>
            </div>

            <WebsiteHtmlAnalysis
              websiteAnalysis={websiteAnalysis}
              websiteAnalysisError={websiteAnalysisError}
            />
          </section>
        </div>
      )}
    </div>
  );
}
