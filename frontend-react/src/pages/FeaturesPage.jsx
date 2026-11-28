import { useMemo, useState } from 'react';
import { SlidersHorizontal, Search, CheckCircle2, Globe, RotateCcw } from 'lucide-react';
import { FEATURE_CATEGORIES, UCI_FEATURES } from '../data/uciFeatures';
import { ErrorCard } from '../components/ApiStatusBanner';
import '../styles/phase3.css';

export default function FeaturesPage({ health, healthError, onRetryHealth }) {
  const [query, setQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [extractionFilter, setExtractionFilter] = useState('all'); // all | url | external

  const liveFeatureSet = useMemo(() => {
    return Array.isArray(health?.feature_names) ? new Set(health.feature_names) : null;
  }, [health]);

  const enrichedFeatures = useMemo(() => {
    return UCI_FEATURES.map((f) => ({
      ...f,
      isUrlActive: liveFeatureSet ? liveFeatureSet.has(f.name) : f.urlExtractable,
    }));
  }, [liveFeatureSet]);

  const filteredFeatures = useMemo(() => {
    const q = query.trim().toLowerCase();
    return enrichedFeatures.filter((f) => {
      if (selectedCategory !== 'All' && f.category !== selectedCategory) return false;
      if (extractionFilter === 'url' && !f.isUrlActive) return false;
      if (extractionFilter === 'external' && f.isUrlActive) return false;
      if (!q) return true;
      return (
        f.name.toLowerCase().includes(q) ||
        f.description.toLowerCase().includes(q) ||
        f.category.toLowerCase().includes(q)
      );
    });
  }, [enrichedFeatures, query, selectedCategory, extractionFilter]);

  const urlCount = enrichedFeatures.filter((f) => f.isUrlActive).length;
  const externalCount = enrichedFeatures.length - urlCount;
  const hasFilters = query !== '' || selectedCategory !== 'All' || extractionFilter !== 'all';

  const resetFilters = () => {
    setQuery('');
    setSelectedCategory('All');
    setExtractionFilter('all');
  };

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <SlidersHorizontal size={14} aria-hidden="true" />
          <span>Complete UCI Feature Documentation (30 Features)</span>
        </div>
        <h1 className="page-title">
          Feature <span>Explorer</span>
        </h1>
        <p className="page-subtitle">
          Explore all 30 UCI Phishing Websites dataset features, ternary encoding meanings, and how
          the {urlCount} URL-extractable live features differ from the {externalCount} features
          requiring webpage, WHOIS, DNS, or traffic data.
        </p>
      </div>

      {healthError && (
        <div style={{ marginBottom: '20px' }}>
          <ErrorCard
            title="Live Backend Schema Notice"
            message={`${healthError} Showing documented 30-feature UCI catalog.`}
            onRetry={onRetryHealth}
          />
        </div>
      )}

      {/* Encoding Legend & Scope Split */}
      <section className="grid-2" style={{ marginBottom: '22px' }}>
        <div className="saas-card">
          <div className="card-heading">
            <SlidersHorizontal size={15} aria-hidden="true" />
            <span>Ternary UCI Encoding Legend</span>
          </div>
          <div className="encoding-list">
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--danger)' }}>
                -1
              </span>
              <span>Phishing indicator</span>
            </div>
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--warn)' }}>
                0
              </span>
              <span>Suspicious or unknown</span>
            </div>
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                1
              </span>
              <span>Legitimate</span>
            </div>
          </div>
        </div>

        <div className="saas-card">
          <div className="card-heading">
            <Globe size={15} aria-hidden="true" />
            <span>URL-Only vs. External Feature Split</span>
          </div>
          <div className="grid-2" style={{ gap: '12px' }}>
            <div className="metric-tile accent-top-teal">
              <div className="metric-label">URL-Extractable (Active)</div>
              <div className="metric-value" style={{ color: 'var(--teal)' }}>
                {urlCount}
              </div>
              <div className="metric-sub">Used in live Option B model</div>
            </div>
            <div className="metric-tile accent-top-cyan">
              <div className="metric-label">External Info Required</div>
              <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                {externalCount}
              </div>
              <div className="metric-sub">Need HTML, WHOIS, DNS, or traffic</div>
            </div>
          </div>
        </div>
      </section>

      {/* Search & Filter Controls */}
      <section className="saas-card filter-toolbar">
        <div className="search-input-wrap">
          <Search size={16} className="search-input-icon" aria-hidden="true" />
          <input
            type="text"
            className="search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search features by name or description (e.g., SSL, Anchor, IP)..."
            aria-label="Search UCI features"
          />
        </div>

        <div className="filter-group">
          <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Category:</span>
          {['All', ...FEATURE_CATEGORIES].map((cat) => (
            <button
              key={cat}
              type="button"
              className={`filter-pill ${selectedCategory === cat ? 'active' : ''}`}
              onClick={() => setSelectedCategory(cat)}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="filter-footer-row">
          <div className="filter-group">
            <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Extraction:</span>
            <button
              type="button"
              className={`filter-pill ${extractionFilter === 'all' ? 'active' : ''}`}
              onClick={() => setExtractionFilter('all')}
            >
              All ({enrichedFeatures.length})
            </button>
            <button
              type="button"
              className={`filter-pill ${extractionFilter === 'url' ? 'active' : ''}`}
              onClick={() => setExtractionFilter('url')}
            >
              URL-Extractable ({urlCount})
            </button>
            <button
              type="button"
              className={`filter-pill ${extractionFilter === 'external' ? 'active' : ''}`}
              onClick={() => setExtractionFilter('external')}
            >
              External Required ({externalCount})
            </button>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Showing {filteredFeatures.length} of {enrichedFeatures.length}
            </span>
            {hasFilters && (
              <button type="button" className="filter-pill" onClick={resetFilters}>
                <RotateCcw size={11} style={{ marginRight: '4px', verticalAlign: 'middle' }} aria-hidden="true" />
                Reset
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Feature Cards Grid */}
      {filteredFeatures.length === 0 ? (
        <div className="saas-card">
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
            No UCI features match your current search or filter criteria.
          </p>
          <button type="button" className="btn-secondary" onClick={resetFilters}>
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reset Filters</span>
          </button>
        </div>
      ) : (
        <section className="grid-2">
          {filteredFeatures.map((feat) => (
            <article key={feat.name} className="saas-card glass-hover feature-doc-card">
              <div className="feature-doc-header">
                <div>
                  <div className="mono" style={{ fontSize: '15px', fontWeight: 700 }}>
                    {feat.name}
                  </div>
                  <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '2px' }}>
                    {feat.category}
                  </div>
                </div>

                {feat.isUrlActive ? (
                  <span className="tag teal">
                    <CheckCircle2 size={11} aria-hidden="true" /> URL-Extractable
                  </span>
                ) : (
                  <span className="tag cyan">
                    <Globe size={11} aria-hidden="true" /> External Required
                  </span>
                )}
              </div>

              <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
                {feat.description}
              </p>

              <div className="encoding-list">
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--danger)' }}>
                    -1
                  </span>
                  <span>{feat.meaningNeg1}</span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--warn)' }}>
                    0
                  </span>
                  <span>{feat.meaningZero}</span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                    1
                  </span>
                  <span>{feat.meaningPos1}</span>
                </div>
              </div>

              <div style={{ fontSize: '12px', color: 'var(--muted)' }}>
                <strong>Data source:</strong> {feat.externalRequirement}
              </div>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
