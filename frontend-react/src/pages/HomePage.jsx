import { Link } from 'react-router-dom';
import {
  ShieldCheck,
  Search,
  BarChart3,
  Brain,
  SlidersHorizontal,
  ArrowRight,
  Cpu,
  Zap,
  Layers,
  Database,
  ArrowUpRight,
  ArrowDownRight,
} from 'lucide-react';
import { LoadingCard, ErrorCard } from '../components/ApiStatusBanner';
import CyberThreatRadar from '../components/CyberThreatRadar';
import '../styles/phase2.css';

const HOW_IT_WORKS_STEPS = [
  {
    num: '01',
    title: 'Submit & Validate URL',
    description:
      'Enter any HTTP/HTTPS URL in the Analyzer. Syntax, scheme, DNS resolution, and SSRF rules (private/localhost/metadata IP checks) run before any network fetch.',
  },
  {
    num: '02',
    title: 'Two-Model Routed Analysis',
    description:
      'Static BeautifulSoup HTML inspection extracts 32 DOM & content features when available and routes cleanly between the 55-feature Combined LightGBM, 23-feature URL-Only Fallback, or Incomplete DOM protection.',
  },
  {
    num: '03',
    title: 'Predictions, Evidence & SHAP',
    description:
      'Inspect calibrated percentage probabilities (summing to 100%), active model selection & threshold, static HTML security evidence, and TreeExplainer SHAP attributions.',
  },
];

const KEY_FEATURES = [
  {
    icon: Cpu,
    title: 'Dual Production LightGBM Router',
    description:
      'Pairs the 55-feature Combined LightGBM (95.46% test accuracy, threshold 0.50) with the 23-feature URL-Only Fallback LightGBM (88.31% test accuracy, threshold 0.65).',
  },
  {
    icon: Zap,
    title: 'Three-Regime Live Routing',
    description:
      'Handles rich HTML pages (Case A), blocked/timed-out/SSRF-protected targets (Case B), and near-empty SPA shells marked explicitly uncertain (Case C).',
  },
  {
    icon: Brain,
    title: 'SHAP Explainable AI',
    description:
      'Computes TreeExplainer Shapley values for the selected 55f or 23f LightGBM model so analysts see which URL, domain, HTML structure, and content features drive risk.',
  },
  {
    icon: BarChart3,
    title: 'Production Evaluation Dashboard',
    description:
      'Evaluates Combined 55f and Fallback 23f LightGBM models on 62,976 domain-grouped samples (9,445 held-out test) across PR-AUC, ROC-AUC, Recall, F1, and FPR.',
  },
  {
    icon: Layers,
    title: 'SSRF-Safe Static HTML Inspection',
    description:
      'Fetches pages using strict private-IP/DNS-rebinding guards, manual redirect validation, timeouts, 2 MB limits, MIME filtering, and BeautifulSoup parsing with zero JS execution.',
  },
  {
    icon: SlidersHorizontal,
    title: '55f / 23f Feature Explorer',
    description:
      'Documents all 20 URL lexical features, 3 domain lexical features, 23 HTML structure/redirect signals, and 9 website content features across both production models.',
  },
];

export default function HomePage({
  health,
  healthLoading,
  healthError,
  modelsData,
  modelsLoading,
  modelsError,
  onRetry,
}) {
  const datasetSamples = modelsData?.dataset_samples
    ? modelsData.dataset_samples.toLocaleString()
    : '62,976';
  const trainSamples = (modelsData?.combined_dataset?.train_samples ?? modelsData?.train_samples ?? 44076).toLocaleString();
  const testSamples = (modelsData?.combined_dataset?.test_samples ?? modelsData?.test_samples ?? 9445).toLocaleString();
  const featureCount = health?.combined_feature_count ?? modelsData?.feature_count ?? 55;
  const fallbackFeatureCount = health?.fallback_feature_count ?? modelsData?.fallback_feature_count ?? 23;
  const shapModel = health?.shap_model || 'PhishGuard Combined LightGBM';

  return (
    <div className="fade-up">
      {/* 1. HERO SECTION WITH DECORATIVE CYBER VISUALIZATION */}
      <section className="hero-shell">
        <div>
          <div className="page-kicker">
            <ShieldCheck size={14} aria-hidden="true" />
            <span>PhishGuard AI · Explainable Cybersecurity ML</span>
          </div>
          <h1 className="hero-title">
            Stay One Step Ahead of <span>Phishing Attacks</span>
          </h1>
          <p className="hero-desc">
            Detect malicious websites using Machine Learning and Explainable AI. Analyze URLs and
            understand why a website is classified as legitimate or phishing.
          </p>
          <div className="hero-cta-row">
            <Link to="/analyzer" className="btn-primary">
              <Search size={16} aria-hidden="true" />
              <span>Analyze URL</span>
              <ArrowRight size={16} aria-hidden="true" />
            </Link>
            <Link to="/dashboard" className="btn-secondary">
              <BarChart3 size={16} aria-hidden="true" />
              <span>Explore Dashboard</span>
            </Link>
          </div>
          <div className="hero-trust-strip">
            <span className="tag teal">Combined (55f) + Fallback (23f)</span>
            <span className="tag cyan">SSRF-Safe HTML Inspection</span>
            <span className="tag">SHAP TreeExplainer</span>
          </div>
        </div>

        <CyberThreatRadar />
      </section>

      {/* 2. PROJECT STATISTICS */}
      <section className="section-block">
        <div className="saas-card">
          <div className="card-heading">
            <Database size={15} aria-hidden="true" />
            <span>Project Statistics</span>
          </div>

          {healthLoading || modelsLoading ? (
            <LoadingCard message="Loading dataset and model statistics from Flask backend..." />
          ) : healthError || modelsError ? (
            <ErrorCard
              title="Backend Telemetry Unavailable"
              message={healthError || modelsError}
              onRetry={onRetry}
            />
          ) : (
            <div className="grid-4">
              <div className="metric-tile accent-top-teal">
                <div className="metric-label">Combined Clean Samples</div>
                <div className="metric-value" style={{ color: 'var(--teal)' }}>
                  {datasetSamples}
                </div>
                <div className="metric-sub">
                  {trainSamples} train / {testSamples} test
                </div>
              </div>

              <div className="metric-tile accent-top-cyan">
                <div className="metric-label">Active Production Router</div>
                <div className="metric-value" style={{ color: 'var(--cyan)', fontSize: '20px' }}>
                  2 LightGBM
                </div>
                <div className="metric-sub">Primary: {health?.best_model || 'PhishGuard Combined LightGBM'}</div>
              </div>

              <div className="metric-tile accent-top-blue">
                <div className="metric-label">Routed Features</div>
                <div className="metric-value">
                  {featureCount} / {fallbackFeatureCount}
                </div>
                <div className="metric-sub">
                  55f Combined · 23f URL Fallback
                </div>
              </div>

              <div className="metric-tile accent-top-purple">
                <div className="metric-label">SHAP Explainability</div>
                <div className="metric-value" style={{ fontSize: '18px', color: 'var(--teal)' }}>
                  {health?.shap_ready ? 'Enabled' : 'Unavailable'}
                </div>
                <div className="metric-sub">TreeExplainer on {shapModel}</div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 3. HOW IT WORKS */}
      <section className="section-block">
        <div className="section-title-row">
          <h2 className="section-title">How It Works</h2>
          <p className="section-desc">
            Deterministic pipeline from URL submission to multi-model classification and SHAP
            explainability.
          </p>
        </div>

        <div className="grid-3">
          {HOW_IT_WORKS_STEPS.map((step) => (
            <div key={step.num} className="saas-card glass-hover step-card">
              <span className="step-badge">{step.num}</span>
              <h3 style={{ fontSize: '17px', fontWeight: 700 }}>{step.title}</h3>
              <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
                {step.description}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* 4. KEY PLATFORM FEATURES */}
      <section className="section-block">
        <div className="section-title-row">
          <h2 className="section-title">Key Platform Features</h2>
          <p className="section-desc">
            Built around leak-free validation, genuine model inference, and transparent risk scoring.
          </p>
        </div>

        <div className="grid-3">
          {KEY_FEATURES.map(({ icon: Icon, title, description }) => (
            <div key={title} className="glass-panel glass-hover">
              <div className="feature-icon-box" aria-hidden="true">
                <Icon size={20} />
              </div>
              <h3 style={{ fontSize: '16px', fontWeight: 700, marginBottom: '8px' }}>{title}</h3>
              <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>{description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 5. EXPLAINABLE AI SECTION */}
      <section className="section-block">
        <div className="saas-card xai-showcase">
          <div>
            <div className="page-kicker">
              <Brain size={14} aria-hidden="true" />
              <span>Transparent AI Decisions</span>
            </div>
            <h2 className="section-title" style={{ marginBottom: '10px' }}>
              Explainable AI with SHAP TreeExplainer
            </h2>
            <p style={{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '18px' }}>
              Rather than returning an opaque score, PhishGuard AI decomposes every{' '}
              {shapModel} prediction into exact per-feature Shapley contributions starting from the
              model&apos;s baseline probability.
            </p>
            <div className="hero-cta-row">
              <Link to="/explainability" className="btn-secondary">
                <Brain size={16} aria-hidden="true" />
                <span>Explore Explainable AI</span>
              </Link>
              <Link to="/features" className="btn-secondary">
                <SlidersHorizontal size={16} aria-hidden="true" />
                <span>Browse 55 Production Features</span>
              </Link>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div className="metric-tile" style={{ borderColor: 'rgba(255, 71, 87, 0.35)' }}>
              <div className="state-row" style={{ color: 'var(--danger)', marginBottom: '4px' }}>
                <ArrowUpRight size={16} aria-hidden="true" />
                <span>Positive SHAP Value (+)</span>
              </div>
              <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                Indicates a URL attribute (e.g., plain HTTP or raw IP host) that increases the
                predicted phishing probability.
              </p>
            </div>
            <div className="metric-tile" style={{ borderColor: 'rgba(0, 212, 170, 0.35)' }}>
              <div className="state-row" style={{ color: 'var(--teal)', marginBottom: '4px' }}>
                <ArrowDownRight size={16} aria-hidden="true" />
                <span>Negative SHAP Value (−)</span>
              </div>
              <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                Indicates a legitimate signal (e.g., valid HTTPS or clean domain structure) that
                reduces phishing risk.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 6. CALL-TO-ACTION SECTION */}
      <section className="cta-banner">
        <div>
          <h2 className="section-title" style={{ marginBottom: '6px' }}>
            Ready to Inspect a Suspicious Link?
          </h2>
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)' }}>
            Run real-time inference across the 55-feature Combined and 23-feature URL Fallback
            LightGBM models and inspect live SHAP attributions.
          </p>
        </div>
        <div className="hero-cta-row">
          <Link to="/analyzer" className="btn-primary">
            <Search size={16} aria-hidden="true" />
            <span>Launch URL Analyzer</span>
            <ArrowRight size={16} aria-hidden="true" />
          </Link>
          <Link to="/dashboard" className="btn-secondary">
            <BarChart3 size={16} aria-hidden="true" />
            <span>Compare Model Metrics</span>
          </Link>
        </div>
      </section>
    </div>
  );
}
