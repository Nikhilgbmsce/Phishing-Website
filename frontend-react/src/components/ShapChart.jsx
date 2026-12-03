import { memo, useEffect, useMemo, useState } from 'react';
import { Brain } from 'lucide-react';
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
} from 'recharts';

function formatValText(val) {
  if (val === null || val === undefined) return 'imputed';
  const num = Number(val);
  if (!Number.isFinite(num)) return String(val);
  return Number.isInteger(num) ? String(num) : num.toFixed(2);
}

function CustomShapTooltip({ active, payload }) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0].payload;
  const isPhish = row.shap > 0;
  return (
    <div className="shap-tooltip">
      <div style={{ fontWeight: 700, marginBottom: '4px' }}>{row.rawFeature}</div>
      <div style={{ color: 'var(--text-secondary)', marginBottom: '4px' }}>
        Extracted value: <span className="mono">{formatValText(row.value)}</span>
      </div>
      <div style={{ color: isPhish ? '#ff4757' : '#00d4aa', fontWeight: 700, marginBottom: row.explanation ? '4px' : 0 }}>
        SHAP: {row.shap >= 0 ? '+' : ''}
        {row.shap.toFixed(4)} ({row.direction})
      </div>
      {row.explanation && (
        <div style={{ fontSize: '11px', color: 'var(--text-secondary)', maxWidth: '240px' }}>
          {row.explanation}
        </div>
      )}
    </div>
  );
}

function formatAxisLabel(featureName, val, compact) {
  const clean = featureName.replace(/_/g, ' ');
  const vStr = formatValText(val);
  if (compact && clean.length > 15) {
    return `${clean.slice(0, 14)}… (${vStr})`;
  }
  return `${clean} (${vStr})`;
}

function ShapChart({ shapValues, baseValue, shapModel, shapStatus }) {
  const [isMobile, setIsMobile] = useState(
    typeof window !== 'undefined' ? window.innerWidth <= 520 : false
  );

  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth <= 520);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const chartData = useMemo(() => {
    if (!Array.isArray(shapValues)) return [];
    return shapValues.map((item) => ({
      label: formatAxisLabel(item.feature, item.value, isMobile),
      rawFeature: item.feature,
      value: item.value,
      shap: Number(item.shap),
      explanation: item.explanation || '',
      direction: item.shap >= 0 ? 'Pushes toward Phishing' : 'Pushes toward Legitimate',
    }));
  }, [shapValues, isMobile]);

  if (chartData.length === 0) {
    return (
      <div className="saas-card fade-up">
        <div className="card-heading">
          <Brain size={15} aria-hidden="true" />
          <span>SHAP Explanation</span>
        </div>
        <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
          {shapStatus === 'failed'
            ? 'Prediction succeeded, but SHAP attribution failed safely for this sample.'
            : 'SHAP explanation is unavailable for this prediction.'}
        </p>
      </div>
    );
  }

  return (
    <div className="saas-card fade-up">
      <div className="card-heading">
        <Brain size={15} aria-hidden="true" />
        <span>SHAP Feature Contributions ({shapModel || 'TreeExplainer'})</span>
      </div>

      <div className="shap-legend">
        <span className="shap-legend-item">
          <span className="shap-swatch" style={{ background: '#ff4757' }} aria-hidden="true" />
          Positive SHAP (+): Pushes toward Phishing
        </span>
        <span className="shap-legend-item">
          <span className="shap-swatch" style={{ background: '#00d4aa' }} aria-hidden="true" />
          Negative SHAP (−): Pushes toward Legitimate
        </span>
      </div>

      <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
        Bar length shows how strongly each URL feature shifted the predicted phishing probability
        away from the baseline rate using <code className="mono">shap.TreeExplainer</code>.
      </p>

      <div className="shap-chart-box" role="img" aria-label="Horizontal bar chart of SHAP feature contributions">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 6, right: isMobile ? 10 : 20, left: 2, bottom: 6 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148, 163, 184, 0.14)" />
            <XAxis
              type="number"
              tick={{ fill: '#cbd5e1', fontSize: isMobile ? 10 : 11 }}
              stroke="#1e2d4d"
            />
            <YAxis
              type="category"
              dataKey="label"
              width={isMobile ? 122 : 162}
              interval={0}
              tick={{ fill: '#e2e8f0', fontSize: isMobile ? 10 : 11 }}
              stroke="#1e2d4d"
            />
            <Tooltip content={<CustomShapTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
            <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.2} />
            <Bar dataKey="shap" radius={[4, 4, 4, 4]} barSize={15}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.rawFeature}
                  fill={entry.shap >= 0 ? '#ff4757' : '#00d4aa'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {typeof baseValue === 'number' && (
        <div
          style={{
            marginTop: '12px',
            paddingTop: '10px',
            borderTop: '1px solid var(--border)',
            fontSize: '12px',
            color: 'var(--text-secondary)',
          }}
        >
          Base expected probability: <span className="mono">{baseValue.toFixed(2)}%</span>{' '}
          · Showing top {shapValues.length} features ordered by |SHAP| magnitude.
        </div>
      )}
    </div>
  );
}

export default memo(ShapChart);
