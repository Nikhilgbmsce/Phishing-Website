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
    title: 'Enter Website URL',
    description:
      'Submit any HTTP or HTTPS URL through the analyzer or select a preset test case. Syntax and scheme are validated before inference.',
  },
  {
    num: '02',
    title: 'Machine Learning Analysis',
    description:
      'The Python Flask API extracts 11 deterministic URL features and runs predict_proba() across all 8 genuinely trained classifiers.',
  },
  {
    num: '03',
    title: 'Get Prediction and Explanation',
    description:
      'Inspect exact phishing/legitimate probabilities, all 8 model votes, and SHAP TreeExplainer feature attributions.',
  },
];

const KEY_FEATURES = [
  {
    icon: Cpu,
    title: 'Multiple ML Models',
    description:
      'Compares Naive Bayes, Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, MLP, and a Stacking Ensemble.',
  },
  {
    icon: Zap,
    title: 'Real-time URL Analysis',
    description:
      'Extracts lexical and structural URL signals on the backend in milliseconds without fragile external webpage scraping.',
  },
  {
    icon: Brain,
    title: 'SHAP Explainable AI',
    description:
      'Computes exact TreeExplainer Shapley values per prediction so analysts see which URL signals drive risk up or down.',
  },
  {
    icon: BarChart3,
    title: 'Model Performance Comparison',
    description:
      'Displays genuine 5-fold cross-validation and held-out test metrics including accuracy, ROC-AUC, Brier score, and F1.',
  },
  {
    icon: Layers,
    title: 'Lightweight ML Pipeline',
    description:
      'Uses stratified splits, CV-only model selection, and compact scikit-learn and boosting models with fast inference latency.',
  },
  {
    icon: SlidersHorizontal,
    title: 'Feature-based Detection',
    description:
      'Strictly aligns training and live inference on the 11 URL-extractable UCI features (-1 phishing, 0 suspicious, 1 legitimate).',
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
    : '11,055';
  const modelCount = health?.models_loaded ?? modelsData?.models?.length ?? 8;
  const featureCount = health?.feature_count ?? modelsData?.feature_count ?? 11;
  const shapModel = health?.shap_model || 'Random Forest';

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
            <span className="tag teal">{modelCount} Trained Models</span>
            <span className="tag cyan">{featureCount} Live URL Features</span>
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
                <div className="metric-label">UCI Dataset Samples</div>
                <div className="metric-value" style={{ color: 'var(--teal)' }}>
                  {datasetSamples}
                </div>
                <div className="metric-sub">
                  {modelsData?.train_samples?.toLocaleString()} train /{' '}
                  {modelsData?.test_samples?.toLocaleString()} test
                </div>
              </div>

              <div className="metric-tile accent-top-cyan">
                <div className="metric-label">ML Models</div>
                <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                  {modelCount}
                </div>
                <div className="metric-sub">Best CV: {health?.best_model || 'Random Forest'}</div>
              </div>

              <div className="metric-tile accent-top-blue">
                <div className="metric-label">Live URL Features</div>
                <div className="metric-value">{featureCount}</div>
                <div className="metric-sub">
                  Mode: <span className="mono">{health?.pipeline_mode || 'url11'}</span>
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
                <span>Browse 30 UCI Features</span>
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
            Run real-time inference across all {modelCount} trained classifiers and inspect live
            SHAP attributions.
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
