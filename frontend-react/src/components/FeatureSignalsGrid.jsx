import { memo } from 'react';
import { Link } from 'react-router-dom';
import { SlidersHorizontal, Info } from 'lucide-react';

function interpretValue(val) {
  if (val === -1) {
    return { cls: 'danger', dotColor: '#ff4757', text: 'Phishing (-1)' };
  }
  if (val === 0) {
    return { cls: 'suspect', dotColor: '#ffa502', text: 'Suspicious (0)' };
  }
  return { cls: 'safe', dotColor: '#00d4aa', text: 'Legitimate (1)' };
}

function FeatureSignalsGrid({ featureDetails, extractionSummary }) {
  const phishCount = featureDetails.filter((d) => Number(d.value) === -1).length;
  const suspCount = featureDetails.filter((d) => Number(d.value) === 0).length;
  const legitCount = featureDetails.filter((d) => Number(d.value) === 1).length;

  return (
    <div className="saas-card fade-up">
      <div className="card-heading">
        <SlidersHorizontal size={15} aria-hidden="true" />
        <span>URL Feature Signals ({featureDetails.length} Extracted Features)</span>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '12px' }}>
        <span className="tag teal">{legitCount} Legitimate (1)</span>
        <span className="tag" style={{ color: 'var(--warn)', borderColor: 'rgba(255, 165, 2, 0.38)' }}>
          {suspCount} Suspicious (0)
        </span>
        <span className="tag danger">{phishCount} Phishing (-1)</span>
      </div>

      {extractionSummary?.note && (
        <p style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
          {extractionSummary.note}
        </p>
      )}

      <div className="signals-grid">
        {featureDetails.map((item) => {
          const val = Number(item.value);
          const info = interpretValue(val);
          return (
            <div
              key={item.feature}
              className={`signal-item ${info.cls}`}
              title={item.note || item.feature}
            >
              <div className="signal-left">
                <span className="signal-dot" style={{ background: info.dotColor }} aria-hidden="true" />
                <span className="signal-name">{item.feature.replace(/_/g, ' ')}</span>
              </div>
              <span className="signal-badge" style={{ color: info.dotColor }}>
                {info.text}
              </span>
            </div>
          );
        })}
      </div>

      <div
        style={{
          marginTop: '14px',
          padding: '10px 12px',
          borderRadius: 'var(--radius-sm)',
          background: 'rgba(6, 182, 212, 0.06)',
          border: '1px solid rgba(6, 182, 212, 0.22)',
          fontSize: '12px',
          color: 'var(--text-secondary)',
          display: 'flex',
          gap: '8px',
          alignItems: 'flex-start',
        }}
      >
        <Info size={15} color="var(--cyan)" style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
        <span>
          Only <strong>11 URL-based features</strong> are extracted during live analysis. The 19
          additional UCI features require live webpage HTML/DOM, WHOIS, DNS, or traffic APIs and
          are excluded from this model.{' '}
          <Link to="/features" style={{ color: 'var(--cyan)', textDecoration: 'underline' }}>
            View all 30 features
          </Link>
        </span>
      </div>
    </div>
  );
}

export default memo(FeatureSignalsGrid);
