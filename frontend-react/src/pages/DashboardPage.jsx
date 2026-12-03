import { useMemo } from 'react';
import {
  BarChart3,
  Award,
  Database,
  Cpu,
  Clock,
  Layers,
  TrendingUp,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { LoadingCard, ErrorCard } from '../components/ApiStatusBanner';
import '../styles/phase3.css';

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload || payload.length === 0) return null;
  const fullName = payload[0]?.payload?.fullName || label;
  return (
    <div className="shap-tooltip">
      <div style={{ fontWeight: 700, marginBottom: '6px' }}>{fullName}</div>
      {payload.map((entry) => (
        <div key={entry.name} style={{ color: entry.color, fontSize: '12px' }}>
          {entry.name}: <span className="mono">{entry.value}</span>
        </div>
      ))}
    </div>
  );
}

function fmtPct(val) {
  return typeof val === 'number' && Number.isFinite(val)
    ? `${(val * 100).toFixed(2)}%`
    : 'Unavailable';
}

function fmtNum(val, digits = 4) {
  return typeof val === 'number' && Number.isFinite(val)
    ? val.toFixed(digits)
    : 'Unavailable';
}

export default function DashboardPage({
  modelsData,
  modelsLoading,
  modelsError,
  onRetryModels,
}) {
  const models = useMemo(
    () => (Array.isArray(modelsData?.models) ? modelsData.models : []),
    [modelsData]
  );
  const productionModels = useMemo(
    () => (Array.isArray(modelsData?.production_models) ? modelsData.production_models : []),
    [modelsData]
  );
  const combinedDataset = modelsData?.combined_dataset || null;
  const legacyUci = modelsData?.legacy_uci || null;
  const primaryProd = productionModels.find((m) => m.role === 'primary_combined') || productionModels[0] || null;
  const fallbackProd = productionModels.find((m) => m.role === 'url_only_fallback') || productionModels[1] || null;

  const bestLegacyModel = useMemo(
    () => models.find((m) => m.is_best) || models[0] || null,
    [models]
  );

  const hasCombinedClassCounts =
    typeof combinedDataset?.legitimate_samples === 'number' &&
    typeof combinedDataset?.phishing_samples === 'number';

  const prodChartData = useMemo(
    () =>
      productionModels.map((pm) => ({
        name: pm.feature_count === 55 ? 'Combined (55f)' : 'URL Fallback (23f)',
        fullName: pm.name,
        'Test Acc (%)': Number((pm.accuracy_pct ?? (pm.accuracy || 0) * 100).toFixed(2)),
        'Phish Recall (%)': Number((pm.recall_pct ?? (pm.recall || 0) * 100).toFixed(2)),
        'PR-AUC (%)': Number(((pm.pr_auc || 0) * 100).toFixed(2)),
      })),
    [productionModels]
  );

  const accuracyChartData = useMemo(
    () =>
      models.map((m) => ({
        name: m.short || m.name,
        fullName: m.name,
        'CV Acc (%)': Number(((m.cv_acc || 0) * 100).toFixed(2)),
        'Test Acc (%)': Number(((m.test_acc || 0) * 100).toFixed(2)),
      })),
    [models]
  );

  const aucChartData = useMemo(
    () =>
      models.map((m) => ({
        name: m.short || m.name,
        fullName: m.name,
        'CV AUC': Number((m.cv_auc || 0).toFixed(4)),
        'Test AUC': Number((m.test_auc || 0).toFixed(4)),
      })),
    [models]
  );

  const timeChartData = useMemo(
    () =>
      models.map((m) => ({
        name: m.short || m.name,
        fullName: m.name,
        'Train Time (s)': Number((m.train_time || 0).toFixed(3)),
      })),
    [models]
  );

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <BarChart3 size={14} aria-hidden="true" />
          <span>Model Performance Dashboard · GET /models</span>
        </div>
        <h1 className="page-title">
          ML Evaluation <span>Dashboard</span>
        </h1>
        <p className="page-subtitle">
          Genuine 5-fold cross-validation and held-out test performance across all trained models,
          served directly from the Flask backend.
        </p>
      </div>

      {modelsLoading ? (
        <LoadingCard message="Loading evaluation metrics and dataset statistics from GET /models..." />
      ) : modelsError ? (
        <ErrorCard
          title="Unable to Load Model Dashboard"
          message={modelsError}
          onRetry={onRetryModels}
        />
      ) : models.length === 0 && productionModels.length === 0 ? (
        <div className="state-box">
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)' }}>
            No model evaluation metrics were returned by the backend.
          </p>
        </div>
      ) : (
        <>
          {/* PRODUCTION KPI SUMMARY ROW */}
          <section className="grid-4" style={{ marginBottom: '22px' }}>
            <div className="metric-tile accent-top-teal">
              <div className="metric-label">Combined Dataset Samples</div>
              <div className="metric-value" style={{ color: 'var(--teal)' }}>
                {combinedDataset
                  ? combinedDataset.total_samples.toLocaleString()
                  : typeof modelsData?.dataset_samples === 'number'
                  ? modelsData.dataset_samples.toLocaleString()
                  : 'Unavailable'}
              </div>
              <div className="metric-sub">
                {combinedDataset
                  ? `${combinedDataset.train_samples.toLocaleString()} train / ${combinedDataset.val_samples.toLocaleString()} val / ${combinedDataset.test_samples.toLocaleString()} test`
                  : 'Split details unavailable'}
              </div>
            </div>

            <div className="metric-tile accent-top-cyan">
              <div className="metric-label">Combined Class Split</div>
              {hasCombinedClassCounts ? (
                <>
                  <div className="metric-value" style={{ fontSize: '18px' }}>
                    {combinedDataset.legitimate_samples.toLocaleString()} /{' '}
                    {combinedDataset.phishing_samples.toLocaleString()}
                  </div>
                  <div className="metric-sub">Legitimate vs. Phishing ({combinedDataset.unique_domains.toLocaleString()} domains)</div>
                </>
              ) : (
                <>
                  <div className="metric-value" style={{ fontSize: '15px', color: 'var(--warn)' }}>
                    Unavailable
                  </div>
                  <div className="metric-sub">Class counts not exposed</div>
                </>
              )}
            </div>

            <div className="metric-tile accent-top-blue">
              <div className="metric-label">Active Production Router</div>
              <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                {productionModels.length} Models
              </div>
              <div className="metric-sub">
                55f Combined (th=0.50) · 23f URL Fallback (th=0.65)
              </div>
            </div>

            <div className="metric-tile accent-top-purple">
              <div className="metric-label">Primary Held-Out Test</div>
              <div className="metric-value" style={{ fontSize: '18px', color: 'var(--teal)' }}>
                {primaryProd ? `${primaryProd.accuracy_pct?.toFixed(2)}%` : 'Unavailable'}
              </div>
              <div className="metric-sub">
                {primaryProd
                  ? `PR-AUC ${fmtNum(primaryProd.pr_auc)} · ROC-AUC ${fmtNum(primaryProd.roc_auc)}`
                  : 'Held-out metrics unavailable'}
              </div>
            </div>
          </section>

          {/* PRODUCTION DUAL-MODEL COMPARISON BANNER & SECTION */}
          {primaryProd && (
            <section className="highlight-banner">
              <div>
                <div className="tag teal" style={{ marginBottom: '8px' }}>
                  <Award size={12} aria-hidden="true" /> Active Production Model (Held-Out Domain-Disjoint Test)
                </div>
                <h2 style={{ fontSize: '22px', fontWeight: 800, marginBottom: '4px' }}>
                  {primaryProd.name}
                </h2>
                <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  {primaryProd.split_name || 'Domain-disjoint held-out test'} · Threshold{' '}
                  <span className="mono">{primaryProd.threshold.toFixed(2)}</span> · Version{' '}
                  <span className="mono">{primaryProd.model_version}</span>
                </p>
              </div>

              <div className="highlight-stats">
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Test Acc</span>
                  <span className="highlight-stat-val">{fmtPct(primaryProd.accuracy)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">PR-AUC</span>
                  <span className="highlight-stat-val">{fmtNum(primaryProd.pr_auc)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">ROC-AUC</span>
                  <span className="highlight-stat-val">{fmtNum(primaryProd.roc_auc)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Phish Prec</span>
                  <span className="highlight-stat-val">{fmtNum(primaryProd.precision)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Phish Recall</span>
                  <span className="highlight-stat-val">{fmtNum(primaryProd.recall)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Phish F1</span>
                  <span className="highlight-stat-val">{fmtNum(primaryProd.f1_score)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">FPR</span>
                  <span className="highlight-stat-val">{fmtPct(primaryProd.fpr)}</span>
                </div>
              </div>
            </section>
          )}

          {productionModels.length > 0 && (
            <section className="grid-2" style={{ marginBottom: '26px' }}>
              <div className="saas-card">
                <div className="card-heading">
                  <TrendingUp size={15} aria-hidden="true" />
                  <span>Production Models: 55-Feature Combined vs 23-Feature Fallback</span>
                </div>
                <div className="chart-card-box" role="img" aria-label="Comparison of 55-feature combined model and 23-feature fallback model on held-out test split">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={prodChartData} margin={{ top: 10, right: 16, left: -8, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
                      <XAxis dataKey="name" interval={0} tick={{ fill: '#e2e8f0', fontSize: 11 }} stroke="#1e2d4d" />
                      <YAxis domain={[50, 100]} tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#1e2d4d" />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="Test Acc (%)" fill="#00d4aa" radius={[4, 4, 0, 0]} barSize={24} />
                      <Bar dataKey="Phish Recall (%)" fill="#06b6d4" radius={[4, 4, 0, 0]} barSize={24} />
                      <Bar dataKey="PR-AUC (%)" fill="#8b5cf6" radius={[4, 4, 0, 0]} barSize={24} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="saas-card">
                <div className="card-heading">
                  <Database size={15} aria-hidden="true" />
                  <span>Production Schema &amp; Threshold Comparison (n = 9,445 Test)</span>
                </div>
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Role &amp; Model</th>
                        <th>Features</th>
                        <th>Threshold</th>
                        <th>Test Acc</th>
                        <th>PR-AUC</th>
                        <th>Recall</th>
                        <th>FPR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {productionModels.map((pm) => (
                        <tr key={pm.role} className={pm.role === 'primary_combined' ? 'best-row' : ''}>
                          <td>
                            <div style={{ fontWeight: 700 }}>{pm.name}</div>
                            <span className={`tag ${pm.role === 'primary_combined' ? 'teal' : 'cyan'}`} style={{ marginTop: '4px' }}>
                              {pm.feature_set}
                            </span>
                          </td>
                          <td className="mono">{pm.feature_count}</td>
                          <td className="mono">{pm.threshold.toFixed(2)}</td>
                          <td className="mono" style={{ color: 'var(--teal)' }}>{fmtPct(pm.accuracy)}</td>
                          <td className="mono">{fmtNum(pm.pr_auc)}</td>
                          <td className="mono">{fmtPct(pm.recall)}</td>
                          <td className="mono">{fmtPct(pm.fpr)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '12px' }}>
                  {fallbackProd
                    ? `Fallback model achieves ${fmtPct(fallbackProd.accuracy)} accuracy (${fmtNum(fallbackProd.pr_auc)} PR-AUC) on URL+Domain features alone when live HTML is blocked or incomplete, whereas full 55-feature HTML+URL analysis reaches ${fmtPct(primaryProd?.accuracy)} accuracy (${fmtNum(primaryProd?.pr_auc)} PR-AUC) with half the false-positive rate.`
                    : ''}
                </p>
              </div>
            </section>
          )}

          {/* SEPARATED LEGACY UCI 11-FEATURE BENCHMARK */}
          <section style={{ marginBottom: '14px' }}>
            <div className="section-divider-label">
              <Layers size={14} aria-hidden="true" />
              <span>
                Preserved Legacy UCI Benchmark (url11 · n ={' '}
                {legacyUci?.dataset_samples?.toLocaleString() || '11,055'} random 80/20 split ·
                Non-Comparable to Combined Test Set)
              </span>
            </div>
          </section>

          {/* Charts Grid: Accuracy & AUC */}
          <section className="grid-2" style={{ marginBottom: '22px' }}>
            <div className="saas-card">
              <div className="card-heading">
                <TrendingUp size={15} aria-hidden="true" />
                <span>Model Accuracy Comparison (%)</span>
              </div>
              <div className="chart-card-box" role="img" aria-label="Bar chart comparing CV and Test accuracy across models">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={accuracyChartData} margin={{ top: 10, right: 16, left: -8, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
                    <XAxis dataKey="name" interval={0} tick={{ fill: '#e2e8f0', fontSize: 11 }} stroke="#1e2d4d" />
                    <YAxis domain={[50, 100]} tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#1e2d4d" />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="CV Acc (%)" fill="#06b6d4" radius={[4, 4, 0, 0]} barSize={18} />
                    <Bar dataKey="Test Acc (%)" fill="#00d4aa" radius={[4, 4, 0, 0]} barSize={18} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="saas-card">
              <div className="card-heading">
                <Cpu size={15} aria-hidden="true" />
                <span>Model ROC-AUC Comparison</span>
              </div>
              <div className="chart-card-box" role="img" aria-label="Bar chart comparing CV and Test ROC-AUC across models">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={aucChartData} margin={{ top: 10, right: 16, left: -4, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
                    <XAxis dataKey="name" interval={0} tick={{ fill: '#e2e8f0', fontSize: 11 }} stroke="#1e2d4d" />
                    <YAxis domain={[0.85, 1]} tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#1e2d4d" />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="CV AUC" fill="#8b5cf6" radius={[4, 4, 0, 0]} barSize={18} />
                    <Bar dataKey="Test AUC" fill="#3b82f6" radius={[4, 4, 0, 0]} barSize={18} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Training Time & Dataset Information */}
          <section className="grid-2" style={{ marginBottom: '22px' }}>
            <div className="saas-card">
              <div className="card-heading">
                <Clock size={15} aria-hidden="true" />
                <span>Model Training &amp; CV Time (Seconds)</span>
              </div>
              <div className="chart-card-box" role="img" aria-label="Bar chart comparing training time in seconds across models">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={timeChartData} margin={{ top: 10, right: 16, left: -8, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
                    <XAxis dataKey="name" interval={0} tick={{ fill: '#e2e8f0', fontSize: 11 }} stroke="#1e2d4d" />
                    <YAxis tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#1e2d4d" />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Bar dataKey="Train Time (s)" fill="#f59e0b" radius={[4, 4, 0, 0]} barSize={24} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="saas-card">
              <div className="card-heading">
                <Database size={15} aria-hidden="true" />
                <span>Legacy Benchmark Schema (url11)</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '13.5px' }}>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Dataset Source:</span>{' '}
                  <strong>{legacyUci?.name || 'UCI Phishing Websites Dataset (url11)'}</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Split Breakdown:</span>{' '}
                  <span>
                    {(legacyUci?.train_samples ?? 8844).toLocaleString()} train /{' '}
                    {(legacyUci?.test_samples ?? 2211).toLocaleString()} test ({bestLegacyModel?.name || 'Random Forest'} held-out test {fmtPct(bestLegacyModel?.test_acc)})
                  </span>
                </div>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Rollback Variable:</span>{' '}
                  <span className="mono">PHISHGUARD_PIPELINE_MODE=url11</span> (11 ternary features)
                </div>
                <div>
                  <div style={{ color: 'var(--muted)', marginBottom: '8px' }}>
                    Active Production Combined Schema ({modelsData?.feature_names?.length ?? 55}):
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                    {(modelsData?.feature_names || []).slice(0, 23).map((f) => (
                      <span key={f} className="tag mono" style={{ fontSize: '11px' }}>
                        {f}
                      </span>
                    ))}
                    {(modelsData?.feature_names?.length ?? 0) > 23 && (
                      <span className="tag cyan" style={{ fontSize: '11px' }}>
                        +{(modelsData?.feature_names?.length ?? 55) - 23} HTML &amp; Content features
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Complete Legacy Performance Table */}
          <section className="saas-card">
            <div className="card-heading">
              <Layers size={15} aria-hidden="true" />
              <span>Legacy UCI 11-Feature Held-Out Evaluation Table (n = {legacyUci?.test_samples ?? 2211})</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Weight</th>
                    <th>CV Acc</th>
                    <th>CV AUC</th>
                    <th>Test Acc</th>
                    <th>Test AUC</th>
                    <th>Brier</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.name} className={m.is_best ? 'best-row' : ''}>
                      <td style={{ fontWeight: 600 }}>
                        {m.name}
                        {m.is_best && (
                          <span className="tag teal" style={{ marginLeft: '6px' }}>
                            Best
                          </span>
                        )}
                        {m.is_stack && (
                          <span className="tag cyan" style={{ marginLeft: '6px' }}>
                            Stack
                          </span>
                        )}
                      </td>
                      <td>
                        <span className="tag">{m.weight || '—'}</span>
                      </td>
                      <td className="mono">{fmtPct(m.cv_acc)}</td>
                      <td className="mono">{fmtNum(m.cv_auc)}</td>
                      <td className="mono" style={{ color: 'var(--teal)' }}>
                        {fmtPct(m.test_acc)}
                      </td>
                      <td className="mono">{fmtNum(m.test_auc)}</td>
                      <td className="mono">{fmtNum(m.brier_score)}</td>
                      <td className="mono">{fmtNum(m.precision)}</td>
                      <td className="mono">{fmtNum(m.recall)}</td>
                      <td className="mono">{fmtNum(m.f1_score)}</td>
                      <td className="mono" style={{ color: 'var(--text-secondary)' }}>
                        {typeof m.train_time === 'number' ? `${m.train_time.toFixed(2)}s` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
