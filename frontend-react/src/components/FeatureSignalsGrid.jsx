import { memo, useState } from 'react';
import { Link } from 'react-router-dom';
import { SlidersHorizontal, Info } from 'lucide-react';

function formatNumericValue(val) {
  if (val === null || val === undefined) return 'Imputed';
  const num = Number(val);
  if (!Number.isFinite(num)) return String(val);
  return Number.isInteger(num) ? String(num) : num.toFixed(3);
}

function FeatureSignalsGrid({ featureDetails, extractionSummary }) {
  const [categoryFilter, setCategoryFilter] = useState('all');

  const filteredDetails =
    categoryFilter === 'all'
      ? featureDetails
      : featureDetails.filter((d) => d.category === categoryFilter);

  const urlDomCount = featureDetails.filter((d) => d.category === 'url_domain').length;
  const htmlCount = featureDetails.filter((d) => d.category === 'html_structure').length;
  const contentCount = featureDetails.filter((d) => d.category === 'content').length;

  return (
    <div className="saas-card fade-up">
      <div className="card-heading">
        <SlidersHorizontal size={15} aria-hidden="true" />
        <span>Extracted Model Features ({featureDetails.length} Active Features)</span>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginBottom: '12px' }}>
        <button
          type="button"
          className={`tag ${categoryFilter === 'all' ? 'cyan' : ''}`}
          style={{ cursor: 'pointer' }}
          onClick={() => setCategoryFilter('all')}
        >
          All ({featureDetails.length})
        </button>
        <button
          type="button"
          className={`tag ${categoryFilter === 'url_domain' ? 'teal' : ''}`}
          style={{ cursor: 'pointer' }}
          onClick={() => setCategoryFilter('url_domain')}
        >
          URL &amp; Domain ({urlDomCount})
        </button>
        {htmlCount > 0 && (
          <button
            type="button"
            className={`tag ${categoryFilter === 'html_structure' ? 'cyan' : ''}`}
            style={{ cursor: 'pointer' }}
            onClick={() => setCategoryFilter('html_structure')}
          >
            HTML Structure ({htmlCount})
          </button>
        )}
        {contentCount > 0 && (
          <button
            type="button"
            className={`tag ${categoryFilter === 'content' ? 'teal' : ''}`}
            style={{ cursor: 'pointer' }}
            onClick={() => setCategoryFilter('content')}
          >
            Page Content ({contentCount})
          </button>
        )}
      </div>

      {extractionSummary?.note && (
        <p style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
          {extractionSummary.note}
        </p>
      )}

      <div className="signals-grid">
        {filteredDetails.map((item) => {
          const valText = formatNumericValue(item.value);
          const isImputed = item.value === null || item.value === undefined;
          return (
            <div
              key={item.feature}
              className={`signal-item ${isImputed ? 'suspect' : 'safe'}`}
              title={`${item.feature} (${item.category || 'feature'}): ${valText}`}
            >
              <div className="signal-left">
                <span
                  className="signal-dot"
                  style={{ background: isImputed ? '#ffa502' : 'var(--cyan)' }}
                  aria-hidden="true"
                />
                <span className="signal-name">{item.feature.replace(/_/g, ' ')}</span>
              </div>
              <span className="signal-badge mono" style={{ color: isImputed ? '#ffa502' : '#e2e8f0' }}>
                {valText}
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
          Features correspond strictly to the active production router schema (55-feature Combined
          LightGBM or 23-feature URL-Only Fallback LightGBM).{' '}
          <Link to="/features" style={{ color: 'var(--cyan)', textDecoration: 'underline' }}>
            Inspect feature guide
          </Link>
        </span>
      </div>
    </div>
  );
}

export default memo(FeatureSignalsGrid);
