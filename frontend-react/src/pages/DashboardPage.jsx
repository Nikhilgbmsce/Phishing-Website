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
  const bestModel = useMemo(
    () => models.find((m) => m.is_best) || models[0] || null,
    [models]
  );

  const hasClassCounts =
    typeof modelsData?.legitimate_samples === 'number' &&
    typeof modelsData?.phishing_samples === 'number';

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
      ) : models.length === 0 ? (
        <div className="state-box">
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)' }}>
            No model evaluation metrics were returned by the backend.
          </p>
        </div>
      ) : (
        <>
          {/* KPI Summary Row */}
          <section className="grid-4" style={{ marginBottom: '22px' }}>
            <div className="metric-tile accent-top-teal">
              <div className="metric-label">Total Dataset Samples</div>
              <div className="metric-value" style={{ color: 'var(--teal)' }}>
                {typeof modelsData?.dataset_samples === 'number'
                  ? modelsData.dataset_samples.toLocaleString()
                  : 'Unavailable'}
              </div>
              <div className="metric-sub">
                {typeof modelsData?.train_samples === 'number' &&
                typeof modelsData?.test_samples === 'number'
                  ? `${modelsData.train_samples.toLocaleString()} train / ${modelsData.test_samples.toLocaleString()} test`
                  : 'Split details unavailable'}
              </div>
            </div>

            <div className="metric-tile accent-top-cyan">
              <div className="metric-label">Class Distribution</div>
              {hasClassCounts ? (
                <>
                  <div className="metric-value" style={{ fontSize: '18px' }}>
                    {modelsData.legitimate_samples.toLocaleString()} /{' '}
                    {modelsData.phishing_samples.toLocaleString()}
                  </div>
                  <div className="metric-sub">Legitimate vs. Phishing</div>
                </>
              ) : (
                <>
                  <div className="metric-value" style={{ fontSize: '15px', color: 'var(--warn)' }}>
                    Unavailable
                  </div>
                  <div className="metric-sub">
                    Class counts not exposed by GET /models
                  </div>
                </>
              )}
            </div>

            <div className="metric-tile accent-top-blue">
              <div className="metric-label">Trained Models</div>
              <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                {models.length}
              </div>
              <div className="metric-sub">
                Mode: <span className="mono">{modelsData?.pipeline_mode || 'Unavailable'}</span> (
                {modelsData?.feature_count ?? '—'} features)
              </div>
            </div>

            <div className="metric-tile accent-top-purple">
              <div className="metric-label">Best CV Model</div>
              <div className="metric-value" style={{ fontSize: '18px', color: 'var(--teal)' }}>
                {modelsData?.best_model || bestModel?.name || 'Unavailable'}
              </div>
              <div className="metric-sub">
                Test Acc: {fmtPct(bestModel?.test_acc)} · AUC: {fmtNum(bestModel?.test_auc)}
              </div>
            </div>
          </section>

          {/* Best Model Highlight Banner */}
          {bestModel && (
            <section className="highlight-banner">
              <div>
                <div className="tag teal" style={{ marginBottom: '8px' }}>
                  <Award size={12} aria-hidden="true" /> Best-Performing Model (CV-Selected)
                </div>
                <h2 style={{ fontSize: '22px', fontWeight: 800, marginBottom: '4px' }}>
                  {bestModel.name}
                </h2>
                <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  Selection: <span className="mono">{modelsData?.selection_criterion || 'CV'}</span>
                </p>
              </div>

              <div className="highlight-stats">
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">CV Acc</span>
                  <span className="highlight-stat-val">{fmtPct(bestModel.cv_acc)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Test Acc</span>
                  <span className="highlight-stat-val">{fmtPct(bestModel.test_acc)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Test AUC</span>
                  <span className="highlight-stat-val">{fmtNum(bestModel.test_auc)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Brier</span>
                  <span className="highlight-stat-val">{fmtNum(bestModel.brier_score)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Precision</span>
                  <span className="highlight-stat-val">{fmtNum(bestModel.precision)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">Recall</span>
                  <span className="highlight-stat-val">{fmtNum(bestModel.recall)}</span>
                </div>
                <div className="highlight-stat">
                  <span className="highlight-stat-lbl">F1</span>
                  <span className="highlight-stat-val">{fmtNum(bestModel.f1_score)}</span>
                </div>
              </div>
            </section>
          )}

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
                <span>Dataset &amp; Pipeline Information</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '13.5px' }}>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Dataset Source:</span>{' '}
                  <strong>UCI Phishing Websites Dataset</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Pipeline Mode:</span>{' '}
                  <span className="mono">{modelsData?.pipeline_mode || 'Unavailable'}</span> (
                  {modelsData?.feature_count ?? '—'} active features)
                </div>
                <div>
                  <span style={{ color: 'var(--muted)' }}>Model Selection:</span>{' '}
                  <span>{modelsData?.selection_criterion || 'Unavailable'}</span>
                </div>
                <div>
                  <div style={{ color: 'var(--muted)', marginBottom: '8px' }}>
                    Active Ordered Features ({modelsData?.feature_names?.length ?? 0}):
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                    {(modelsData?.feature_names || []).map((f) => (
                      <span key={f} className="tag mono" style={{ fontSize: '11px' }}>
                        {f}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Complete Performance Table */}
          <section className="saas-card">
            <div className="card-heading">
              <Layers size={15} aria-hidden="true" />
              <span>Detailed Held-Out Evaluation Table (n = {modelsData?.test_samples ?? '—'})</span>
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
