import { memo } from 'react';
import { ShieldAlert, ShieldCheck, AlertTriangle } from 'lucide-react';

function ProbabilityGauge({
  phishingProbability,
  legitimateProbability,
  label,
  bestModel,
  threshold,
  uncertainIncompleteDom,
  analysisMode,
}) {
  const phishPct = Math.min(100, Math.max(0, Number(phishingProbability) || 0));
  const legitPct =
    typeof legitimateProbability === 'number'
      ? Math.min(100, Math.max(0, Number(legitimateProbability)))
      : Number((100 - phishPct).toFixed(2));
  const isPhish = label === 0;

  const riskLevel = uncertainIncompleteDom
    ? 'MEDIUM'
    : phishPct >= 70
    ? 'HIGH'
    : isPhish || phishPct >= 30
    ? 'MEDIUM'
    : 'LOW';

  const color =
    riskLevel === 'HIGH'
      ? '#ff4757'
      : riskLevel === 'MEDIUM'
      ? '#ffa502'
      : '#00d4aa';

  const maxDash = 251.3;
  const dashOffset = maxDash - (phishPct / 100) * maxDash;

  const verdictClass =
    riskLevel === 'HIGH' ? 'danger' : riskLevel === 'MEDIUM' ? 'suspect' : 'safe';

  return (
    <div className="saas-card fade-up">
      <div className="card-heading">
        {isPhish ? <ShieldAlert size={15} aria-hidden="true" /> : <ShieldCheck size={15} aria-hidden="true" />}
        <span>Primary Prediction ({bestModel || 'Primary Model'})</span>
      </div>

      <div className="gauge-card-body">
        <svg
          className="gauge-svg"
          viewBox="0 0 200 120"
          role="img"
          aria-label={`Phishing probability gauge showing ${phishPct.toFixed(2)} percent`}
        >
          <path
            className="gauge-track"
            d="M 20 110 A 80 80 0 0 1 180 110"
            strokeDasharray={maxDash}
            strokeDashoffset={0}
          />
          <path
            className="gauge-fill"
            d="M 20 110 A 80 80 0 0 1 180 110"
            stroke={color}
            strokeDasharray={maxDash}
            strokeDashoffset={dashOffset}
          />
          <text
            x="100"
            y="95"
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="11"
            fontFamily="Inter, sans-serif"
          >
            Phishing Risk
          </text>
        </svg>

        <div className="gauge-pct" style={{ color }}>
          {phishPct.toFixed(2)}%
        </div>
        <div className="gauge-caption">
          phishing probability
          {typeof threshold === 'number' ? ` · decision threshold ${(threshold * 100).toFixed(0)}%` : ''}
        </div>

        <div className={`verdict-banner ${verdictClass}`} role="status">
          {isPhish ? (
            <ShieldAlert size={18} aria-hidden="true" />
          ) : riskLevel === 'MEDIUM' ? (
            <AlertTriangle size={18} aria-hidden="true" />
          ) : (
            <ShieldCheck size={18} aria-hidden="true" />
          )}
          <span>
            {uncertainIncompleteDom
              ? isPhish
                ? 'PHISHING (UNCERTAIN / INCOMPLETE DOM) — Inspect Carefully'
                : 'UNCERTAIN (INCOMPLETE DOM) — Fallback URL Estimate'
              : isPhish
              ? analysisMode === 'url_only_fallback'
                ? 'PHISHING — Detected via URL-Only Fallback'
                : 'PHISHING — Malicious Signals Detected'
              : riskLevel === 'MEDIUM'
              ? 'LEGITIMATE — Moderate Risk Signals'
              : 'LEGITIMATE — URL Appears Safe'}
          </span>
        </div>

        <div className="prob-split-grid">
          <div className="metric-tile">
            <div className="metric-label">Phishing</div>
            <div className="metric-value" style={{ fontSize: '17px', color: '#ff4757' }}>
              {phishPct.toFixed(2)}%
            </div>
          </div>
          <div className="metric-tile">
            <div className="metric-label">Legitimate</div>
            <div className="metric-value" style={{ fontSize: '17px', color: '#00d4aa' }}>
              {legitPct.toFixed(2)}%
            </div>
          </div>
          <div className="metric-tile">
            <div className="metric-label">Risk Level</div>
            <div className="metric-value" style={{ fontSize: '17px', color }}>
              {riskLevel}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default memo(ProbabilityGauge);
