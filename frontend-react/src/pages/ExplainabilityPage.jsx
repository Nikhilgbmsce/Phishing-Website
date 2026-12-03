import { Link } from 'react-router-dom';
import {
  Brain,
  Search,
  ArrowUpRight,
  ArrowDownRight,
  Info,
  Sparkles,
  ShieldCheck,
} from 'lucide-react';
import { LoadingCard, ErrorCard } from '../components/ApiStatusBanner';
import ShapChart from '../components/ShapChart';
import { COMBINED_FEATURE_CATEGORY_MAP } from '../data/combinedFeatures';
import { usePrediction } from '../context/PredictionContext';
import '../styles/phase3.css';

function getFeatureCategoryLabel(featureName) {
  return COMBINED_FEATURE_CATEGORY_MAP[featureName] || 'URL & Domain';
}

export default function ExplainabilityPage({
  health,
  healthLoading,
  healthError,
  onRetryHealth,
}) {
  const { latestUrl, latestResult } = usePrediction();

  const shapValues = Array.isArray(latestResult?.shap_values)
    ? latestResult.shap_values
    : [];

  const phishingPushers = shapValues.filter((s) => s.shap > 0);
  const legitPushers = shapValues.filter((s) => s.shap < 0);
  const topContributors = shapValues.slice(0, 3);

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <Brain size={14} aria-hidden="true" />
          <span>Explainable AI · SHAP TreeExplainer</span>
        </div>
        <h1 className="page-title">
          SHAP <span>Explainability</span>
        </h1>
        <p className="page-subtitle">
          Inspect exact Shapley additive feature contributions from the latest URL analysis without
          losing state across route navigation.
        </p>
      </div>

      {healthLoading ? (
        <div style={{ marginBottom: '20px' }}>
          <LoadingCard message="Checking SHAP explainer status via GET /health..." />
        </div>
      ) : healthError ? (
        <div style={{ marginBottom: '20px' }}>
          <ErrorCard
            title="SHAP Status Unavailable"
            message={healthError}
            onRetry={onRetryHealth}
          />
        </div>
      ) : null}

      {!latestResult ? (
        <section className="saas-card" style={{ marginBottom: '22px' }}>
          <div className="card-heading">
            <ShieldCheck size={15} aria-hidden="true" />
            <span>No URL Prediction Available Yet</span>
          </div>
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '18px' }}>
            Analyze a website URL first to inspect its real SHAP feature contributions, baseline
            probability (<code className="mono">base_value</code>), and directional drivers.
            PhishGuard AI never displays dummy SHAP explanations.
          </p>
          <Link to="/analyzer" className="btn-primary">
            <Search size={16} aria-hidden="true" />
            <span>Analyze a URL</span>
          </Link>
        </section>
      ) : (
        <>
          {/* Latest Analyzed URL Summary */}
          <section className="highlight-banner">
            <div style={{ minWidth: 0 }}>
              <div className="tag teal" style={{ marginBottom: '8px' }}>
                Explaining Latest Analysis · {latestResult.shap_model || health?.shap_model}
              </div>
              <div
                className="mono"
                style={{
                  fontSize: '15px',
                  fontWeight: 700,
                  overflowWrap: 'anywhere',
                  marginBottom: '6px',
                }}
              >
                {latestUrl}
              </div>
              <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                Verdict:{' '}
                <strong
                  style={{
                    color:
                      (latestResult.predicted_class ?? latestResult.label) === 0
                        ? 'var(--danger)'
                        : 'var(--teal)',
                  }}
                >
                  {(latestResult.predicted_class ?? latestResult.label) === 0
                    ? 'PHISHING'
                    : 'LEGITIMATE'}
                </strong>{' '}
                · Phishing Probability:{' '}
                <span className="mono">
                  {Number(latestResult.phishing_probability).toFixed(2)}%
                </span>{' '}
                · Mode: <span className="mono">{latestResult.analysis_mode || latestResult.pipeline_mode}</span>
              </div>
            </div>

            <div className="highlight-stats">
              <div className="highlight-stat">
                <span className="highlight-stat-lbl">SHAP Base Value</span>
                <span className="highlight-stat-val">
                  {typeof latestResult.base_value === 'number'
                    ? `${Number(latestResult.base_value).toFixed(2)}%`
                    : 'Unavailable'}
                </span>
              </div>
              <div className="highlight-stat">
                <span className="highlight-stat-lbl">Phishing Drivers (+)</span>
                <span className="highlight-stat-val" style={{ color: 'var(--danger)' }}>
                  {phishingPushers.length}
                </span>
              </div>
              <div className="highlight-stat">
                <span className="highlight-stat-lbl">Legitimate Drivers (−)</span>
                <span className="highlight-stat-val" style={{ color: 'var(--teal)' }}>
                  {legitPushers.length}
                </span>
              </div>
            </div>
          </section>

          {/* Top Contributing Features */}
          <section className="saas-card" style={{ marginBottom: '22px' }}>
            <div className="card-heading">
              <Sparkles size={15} aria-hidden="true" />
              <span>Top Contributing Features</span>
            </div>
            <div className="grid-3">
              {topContributors.map((item, idx) => {
                const isPhish = item.shap >= 0;
                return (
                  <div
                    key={item.feature}
                    className={`metric-tile ${isPhish ? '' : 'accent-top-teal'}`}
                    style={isPhish ? { borderTop: '2px solid var(--danger)' } : undefined}
                  >
                    <div className="metric-label">
                      Rank #{idx + 1} · {getFeatureCategoryLabel(item.feature)}
                    </div>
                    <div style={{ fontSize: '15px', fontWeight: 700, marginBottom: '4px', overflowWrap: 'anywhere' }}>
                      {item.feature.replace(/_/g, ' ')}
                    </div>
                    <div
                      className="mono"
                      style={{
                        fontSize: '18px',
                        fontWeight: 700,
                        color: isPhish ? 'var(--danger)' : 'var(--teal)',
                      }}
                    >
                      {item.shap >= 0 ? '+' : ''}
                      {item.shap.toFixed(4)}
                    </div>
                    <div className="metric-sub">
                      Value: <span className="mono">{item.value ?? 'imputed'}</span> ·{' '}
                      {isPhish ? 'Toward Phishing' : 'Toward Legitimate'}
                    </div>
                    {item.explanation && (
                      <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '6px' }}>
                        {item.explanation}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          {/* Main SHAP Recharts Chart */}
          <section style={{ marginBottom: '22px' }}>
            <ShapChart
              shapValues={shapValues}
              baseValue={latestResult.base_value}
              shapModel={latestResult.shap_model || health?.shap_model}
              shapStatus={latestResult.shap_explanation_status}
            />
          </section>

          {/* Features Pushing Towards Phishing vs Legitimate */}
          <section className="grid-2" style={{ marginBottom: '22px' }}>
            <div className="saas-card" style={{ borderColor: 'rgba(255, 71, 87, 0.3)' }}>
              <div className="card-heading" style={{ color: 'var(--danger)' }}>
                <ArrowUpRight size={15} aria-hidden="true" />
                <span>Pushing Toward Phishing ({phishingPushers.length})</span>
              </div>
              {phishingPushers.length === 0 ? (
                <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  No features pushed positively toward phishing for this URL.
                </p>
              ) : (
                <div className="shap-split-list">
                  {phishingPushers.map((item) => (
                    <div key={item.feature} className="shap-contrib-row phish">
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontSize: '13px', fontWeight: 600, overflowWrap: 'anywhere' }}>
                          {item.feature.replace(/_/g, ' ')}{' '}
                          <span className="tag" style={{ fontSize: '10px', marginLeft: '4px' }}>
                            {getFeatureCategoryLabel(item.feature)}
                          </span>
                        </div>
                        <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
                          Extracted value: <span className="mono">{item.value ?? 'imputed'}</span>
                        </div>
                      </div>
                      <span className="mono" style={{ color: 'var(--danger)', fontWeight: 700, flexShrink: 0 }}>
                        +{item.shap.toFixed(4)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="saas-card" style={{ borderColor: 'rgba(0, 212, 170, 0.3)' }}>
              <div className="card-heading">
                <ArrowDownRight size={15} aria-hidden="true" />
                <span>Pushing Toward Legitimate ({legitPushers.length})</span>
              </div>
              {legitPushers.length === 0 ? (
                <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  No features pushed negatively toward legitimate for this URL.
                </p>
              ) : (
                <div className="shap-split-list">
                  {legitPushers.map((item) => (
                    <div key={item.feature} className="shap-contrib-row legit">
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontSize: '13px', fontWeight: 600, overflowWrap: 'anywhere' }}>
                          {item.feature.replace(/_/g, ' ')}{' '}
                          <span className="tag" style={{ fontSize: '10px', marginLeft: '4px' }}>
                            {getFeatureCategoryLabel(item.feature)}
                          </span>
                        </div>
                        <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
                          Extracted value: <span className="mono">{item.value ?? 'imputed'}</span>
                        </div>
                      </div>
                      <span className="mono" style={{ color: 'var(--teal)', fontWeight: 700, flexShrink: 0 }}>
                        {item.shap.toFixed(4)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
        </>
      )}

      {/* Educational Explanation of SHAP vs HTML Evidence */}
      <section className="saas-card">
        <div className="card-heading">
          <Info size={15} aria-hidden="true" />
          <span>How to Interpret SHAP Values vs. HTML Evidence</span>
        </div>
        <div className="grid-2">
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: 700, marginBottom: '8px' }}>
              SHAP Attribution (Model-Specific)
            </h3>
            <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
              Explains which features in the active routed model (<strong>55-feature Combined LightGBM</strong>{' '}
              or <strong>23-feature URL-Only Fallback LightGBM</strong>) pushed the predicted phishing
              probability up (<span className="mono">+</span>) or down (<span className="mono">−</span>)
              relative to its training baseline.
            </p>
          </div>
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: 700, marginBottom: '8px' }}>
              Distinct from Raw HTML Evidence
            </h3>
            <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
              Page titles, redirect chains, and security indicator cards on the{' '}
              <Link to="/analyzer" style={{ color: 'var(--cyan)', textDecoration: 'underline' }}>
                Analyzer page
              </Link>{' '}
              report observable webpage facts from static HTML, whereas SHAP strictly quantifies ML feature
              weight contributions.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
