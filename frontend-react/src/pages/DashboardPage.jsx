import { useMemo } from 'react';
import {
  BarChart3,
  Award,
  Database,
  Cpu,
  Layers,
  TrendingUp,
  GitBranch,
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
  const productionModels = useMemo(
    () => (Array.isArray(modelsData?.production_models) ? modelsData.production_models : []),
    [modelsData]
  );
  const combinedDataset = modelsData?.combined_dataset || null;
  const primaryProd =
    productionModels.find((m) => m.role === 'primary_combined') || productionModels[0] || null;
  const fallbackProd =
    productionModels.find((m) => m.role === 'url_only_fallback') || productionModels[1] || null;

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

  const discriminationChartData = useMemo(
    () =>
      productionModels.map((pm) => ({
        name: pm.feature_count === 55 ? 'Combined (55f)' : 'URL Fallback (23f)',
        fullName: pm.name,
        'ROC-AUC': Number((pm.roc_auc || 0).toFixed(4)),
        'PR-AUC': Number((pm.pr_auc || 0).toFixed(4)),
        'Phish F1': Number((pm.f1_score || 0).toFixed(4)),
        'Phish Prec': Number((pm.precision || 0).toFixed(4)),
      })),
    [productionModels]
  );

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <BarChart3 size={14} aria-hidden="true" />
          <span>Production Evaluation Dashboard · 55f Combined &amp; 23f Fallback</span>
        </div>
        <h1 className="page-title">
          Production ML <span>Dashboard</span>
        </h1>
        <p className="page-subtitle">
          Held-out domain-disjoint evaluation metrics for the active PhishGuard Combined LightGBM
          (55 features) and URL-Only Fallback LightGBM (23 features) production models.
        </p>
      </div>

      {modelsLoading ? (
        <LoadingCard message="Loading production model evaluation metrics from GET /models..." />
      ) : modelsError ? (
        <ErrorCard
          title="Unable to Load Model Dashboard"
          message={modelsError}
          onRetry={onRetryModels}
        />
      ) : productionModels.length === 0 ? (
        <div className="state-box">
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)' }}>
            No production model evaluation metrics were returned by the backend.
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
                  : '62,976'}
              </div>
              <div className="metric-sub">
                {combinedDataset
                  ? `${combinedDataset.train_samples.toLocaleString()} train / ${combinedDataset.val_samples.toLocaleString()} val / ${combinedDataset.test_samples.toLocaleString()} test`
                  : 'Domain-disjoint splits'}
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
                  <div className="metric-sub">
                    Legitimate vs. Phishing ({combinedDataset.unique_domains.toLocaleString()} domains)
                  </div>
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
                {productionModels.length} LightGBM
              </div>
              <div className="metric-sub">55f Combined (th=0.50) · 23f URL Fallback (th=0.65)</div>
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

          {/* PRIMARY PRODUCTION MODEL HIGHLIGHT BANNER */}
          {primaryProd && (
            <section className="highlight-banner">
              <div>
                <div className="tag teal" style={{ marginBottom: '8px' }}>
                  <Award size={12} aria-hidden="true" /> Active Primary Model (Held-Out Domain-Disjoint Test)
                </div>
                <h2 style={{ fontSize: '22px', fontWeight: 800, marginBottom: '4px' }}>
                  {primaryProd.name}
                </h2>
                <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  {primaryProd.split_name || 'Held-out domain-disjoint test split (n = 9,445)'} · Threshold{' '}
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

          {/* PRODUCTION DUAL-MODEL COMPARISON CHARTS */}
          <section className="grid-2" style={{ marginBottom: '22px' }}>
            <div className="saas-card">
              <div className="card-heading">
                <TrendingUp size={15} aria-hidden="true" />
                <span>Accuracy, Recall &amp; PR-AUC: 55f Combined vs 23f Fallback (%)</span>
              </div>
              <div
                className="chart-card-box"
                role="img"
                aria-label="Comparison of 55-feature combined model and 23-feature fallback model percentages on held-out test split"
              >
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
                <Cpu size={15} aria-hidden="true" />
                <span>ROC-AUC, PR-AUC, F1 &amp; Precision Comparison</span>
              </div>
              <div
                className="chart-card-box"
                role="img"
                aria-label="Comparison of ROC-AUC, PR-AUC, Phishing F1, and Precision between 55-feature Combined and 23-feature Fallback models"
              >
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={discriminationChartData} margin={{ top: 10, right: 16, left: -4, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
                    <XAxis dataKey="name" interval={0} tick={{ fill: '#e2e8f0', fontSize: 11 }} stroke="#1e2d4d" />
                    <YAxis domain={[0.6, 1]} tick={{ fill: '#cbd5e1', fontSize: 11 }} stroke="#1e2d4d" />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="ROC-AUC" fill="#3b82f6" radius={[4, 4, 0, 0]} barSize={20} />
                    <Bar dataKey="PR-AUC" fill="#8b5cf6" radius={[4, 4, 0, 0]} barSize={20} />
                    <Bar dataKey="Phish F1" fill="#00d4aa" radius={[4, 4, 0, 0]} barSize={20} />
                    <Bar dataKey="Phish Prec" fill="#06b6d4" radius={[4, 4, 0, 0]} barSize={20} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* COMPLETE PRODUCTION EVALUATION TABLE */}
          <section className="saas-card" style={{ marginBottom: '22px' }}>
            <div className="card-heading">
              <Database size={15} aria-hidden="true" />
              <span>Production Model Evaluation Metrics (n = {combinedDataset?.test_samples?.toLocaleString() || '9,445'} Held-Out Domain-Disjoint Test)</span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Role &amp; Model</th>
                    <th>Features</th>
                    <th>Threshold</th>
                    <th>Test Acc</th>
                    <th>ROC-AUC</th>
                    <th>PR-AUC</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>FPR</th>
                  </tr>
                </thead>
                <tbody>
                  {productionModels.map((pm) => (
                    <tr key={pm.role} className={pm.role === 'primary_combined' ? 'best-row' : ''}>
                      <td>
                        <div style={{ fontWeight: 700 }}>
                          {pm.name}
                          {pm.role === 'primary_combined' && (
                            <span className="tag teal" style={{ marginLeft: '6px' }}>
                              Primary
                            </span>
                          )}
                          {pm.role === 'url_only_fallback' && (
                            <span className="tag cyan" style={{ marginLeft: '6px' }}>
                              Fallback
                            </span>
                          )}
                        </div>
                        <span className="tag mono" style={{ marginTop: '4px' }}>
                          {pm.feature_set}
                        </span>
                      </td>
                      <td className="mono">{pm.feature_count}</td>
                      <td className="mono">{pm.threshold.toFixed(2)}</td>
                      <td className="mono" style={{ color: 'var(--teal)' }}>
                        {fmtPct(pm.accuracy)}
                      </td>
                      <td className="mono">{fmtNum(pm.roc_auc)}</td>
                      <td className="mono">{fmtNum(pm.pr_auc)}</td>
                      <td className="mono">{fmtNum(pm.precision)}</td>
                      <td className="mono">{fmtPct(pm.recall)}</td>
                      <td className="mono">{fmtNum(pm.f1_score)}</td>
                      <td className="mono">{fmtPct(pm.fpr)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '12px' }}>
              {fallbackProd
                ? `${primaryProd?.name || 'PhishGuard Combined LightGBM'} (55 features) reaches ${fmtPct(primaryProd?.accuracy)} test accuracy (${fmtNum(primaryProd?.pr_auc)} PR-AUC, ${fmtPct(primaryProd?.fpr)} FPR) when static HTML DOM structure is available, while ${fallbackProd.name} (23 URL + domain lexical features) sustains ${fmtPct(fallbackProd.accuracy)} accuracy (${fmtNum(fallbackProd.pr_auc)} PR-AUC) whenever HTML inspection is blocked, times out, or encounters an incomplete SPA shell.`
                : ''}
            </p>
          </section>

          {/* PRODUCTION ROUTING & SCHEMA ARCHITECTURE */}
          <section className="grid-2">
            <div className="saas-card">
              <div className="card-heading">
                <GitBranch size={15} aria-hidden="true" />
                <span>Three-Regime Live Inference Routing</span>
              </div>
              <div className="encoding-list">
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                    Case A
                  </span>
                  <span>
                    Meaningful static HTML extracted safely (non-JS BeautifulSoup) → routes to{' '}
                    <strong>55-feature Combined LightGBM</strong> (threshold 0.50).
                  </span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--cyan)' }}>
                    Case B
                  </span>
                  <span>
                    HTTP error, timeout, SSRF guard block, non-HTML MIME, or <span className="mono">include_html=false</span> →
                    routes cleanly to <strong>23-feature URL-Only Fallback LightGBM</strong> (threshold 0.65).
                  </span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--warn)' }}>
                    Case C
                  </span>
                  <span>
                    Empty or client-rendered SPA shell detected → routes to <strong>23-feature Fallback LightGBM</strong>{' '}
                    and flags explicit Incomplete DOM Uncertainty.
                  </span>
                </div>
              </div>
            </div>

            <div className="saas-card">
              <div className="card-heading">
                <Layers size={15} aria-hidden="true" />
                <span>Production Feature Allocation (55 Total / 23 Fallback)</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '13.5px' }}>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Dataset Source:</span>{' '}
                  <strong>{combinedDataset?.name || 'Combined CompPhish + Ariyadasa Clean Dataset'}</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Feature Breakdown:</span>{' '}
                  <span>20 URL lexical + 3 domain lexical (23 shared with Fallback) + 23 HTML structure + 9 webpage content</span>
                </div>
                <div>
                  <div style={{ color: 'var(--muted)', marginBottom: '8px' }}>
                    23 URL &amp; Domain Lexical Features + 32 HTML &amp; Content Features ({modelsData?.feature_names?.length ?? 55}):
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
        </>
      )}
    </div>
  );
}
