import { useMemo, useState } from 'react';
import { SlidersHorizontal, Search, CheckCircle2, Globe, RotateCcw, Layers } from 'lucide-react';
import {
  COMBINED_FEATURES,
  COMBINED_FEATURE_CATEGORIES,
} from '../data/combinedFeatures';
import { FEATURE_CATEGORIES, UCI_FEATURES } from '../data/uciFeatures';
import { ErrorCard } from '../components/ApiStatusBanner';
import '../styles/phase3.css';

export default function FeaturesPage({ health, healthError, onRetryHealth }) {
  const defaultSchema = health?.pipeline_mode === 'url11' ? 'uci' : 'production';
  const [schemaView, setSchemaView] = useState(defaultSchema); // production | uci
  const [query, setQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [scopeFilter, setScopeFilter] = useState('all'); // all | fallback | combined_only | url | external

  const activeCategories =
    schemaView === 'production' ? COMBINED_FEATURE_CATEGORIES : FEATURE_CATEGORIES;

  const filteredProduction = useMemo(() => {
    const q = query.trim().toLowerCase();
    return COMBINED_FEATURES.filter((f) => {
      if (selectedCategory !== 'All' && f.category !== selectedCategory) return false;
      if (scopeFilter === 'fallback' && !f.inFallback) return false;
      if (scopeFilter === 'combined_only' && f.inFallback) return false;
      if (!q) return true;
      return (
        f.name.toLowerCase().includes(q) ||
        f.description.toLowerCase().includes(q) ||
        f.category.toLowerCase().includes(q)
      );
    });
  }, [query, selectedCategory, scopeFilter]);

  const filteredUci = useMemo(() => {
    const q = query.trim().toLowerCase();
    return UCI_FEATURES.filter((f) => {
      if (selectedCategory !== 'All' && f.category !== selectedCategory) return false;
      if (scopeFilter === 'url' && !f.urlExtractable) return false;
      if (scopeFilter === 'external' && f.urlExtractable) return false;
      if (!q) return true;
      return (
        f.name.toLowerCase().includes(q) ||
        f.description.toLowerCase().includes(q) ||
        f.category.toLowerCase().includes(q)
      );
    });
  }, [query, selectedCategory, scopeFilter]);

  const activeList = schemaView === 'production' ? filteredProduction : filteredUci;
  const totalCount =
    schemaView === 'production' ? COMBINED_FEATURES.length : UCI_FEATURES.length;
  const fallbackCount = COMBINED_FEATURES.filter((f) => f.inFallback).length;
  const htmlContentCount = COMBINED_FEATURES.length - fallbackCount;
  const uciUrlCount = UCI_FEATURES.filter((f) => f.urlExtractable).length;
  const uciExternalCount = UCI_FEATURES.length - uciUrlCount;

  const hasFilters = query !== '' || selectedCategory !== 'All' || scopeFilter !== 'all';

  const switchSchema = (nextView) => {
    setSchemaView(nextView);
    setSelectedCategory('All');
    setScopeFilter('all');
  };

  const resetFilters = () => {
    setQuery('');
    setSelectedCategory('All');
    setScopeFilter('all');
  };

  return (
    <div className="fade-up">
      <div className="page-header">
        <div className="page-kicker">
          <SlidersHorizontal size={14} aria-hidden="true" />
          <span>
            {schemaView === 'production'
              ? 'Production Combined (55f) & Fallback (23f) Schema'
              : 'Legacy UCI Rollback Schema (30f Catalog / 11f url11)'}
          </span>
        </div>
        <h1 className="page-title">
          Feature <span>Explorer</span>
        </h1>
        <p className="page-subtitle">
          {schemaView === 'production'
            ? 'Inspect all 55 production features across URL & Domain lexical signals (23 shared with the URL-only fallback), HTML Structure & Redirects (23), and Webpage Content (9).'
            : 'Explore all 30 UCI Phishing Websites dataset features, ternary encoding meanings, and the 11 URL-only features preserved for legacy rollback mode.'}
        </p>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '14px' }}>
          <button
            type="button"
            className={`filter-pill ${schemaView === 'production' ? 'active' : ''}`}
            onClick={() => switchSchema('production')}
          >
            <Layers size={12} style={{ marginRight: '5px', verticalAlign: 'middle' }} aria-hidden="true" />
            Production Schema (55f Combined / 23f Fallback)
          </button>
          <button
            type="button"
            className={`filter-pill ${schemaView === 'uci' ? 'active' : ''}`}
            onClick={() => switchSchema('uci')}
          >
            Legacy UCI Schema (30f Catalog / 11f Rollback)
          </button>
        </div>
      </div>

      {healthError && (
        <div style={{ marginBottom: '20px' }}>
          <ErrorCard
            title="Live Backend Schema Notice"
            message={`${healthError} Showing documented schema catalog.`}
            onRetry={onRetryHealth}
          />
        </div>
      )}

      {/* Summary Split */}
      {schemaView === 'production' ? (
        <section className="grid-2" style={{ marginBottom: '22px' }}>
          <div className="saas-card">
            <div className="card-heading">
              <SlidersHorizontal size={15} aria-hidden="true" />
              <span>Model Feature Allocation</span>
            </div>
            <div className="encoding-list">
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                  23
                </span>
                <span>URL &amp; Domain features (always available; used by Fallback &amp; Combined)</span>
              </div>
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--cyan)' }}>
                  23
                </span>
                <span>HTML Structure &amp; Redirect features (Combined 55f only, non-JS BeautifulSoup)</span>
              </div>
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--text)' }}>
                  9
                </span>
                <span>Webpage Content &amp; Text features (Combined 55f only, title/body/buttons/images)</span>
              </div>
            </div>
          </div>

          <div className="saas-card">
            <div className="card-heading">
              <Globe size={15} aria-hidden="true" />
              <span>Combined vs. Fallback Schema Split</span>
            </div>
            <div className="grid-2" style={{ gap: '12px' }}>
              <div className="metric-tile accent-top-teal">
                <div className="metric-label">URL-Only Fallback</div>
                <div className="metric-value" style={{ color: 'var(--teal)' }}>
                  {fallbackCount}
                </div>
                <div className="metric-sub">Zero external fetch required</div>
              </div>
              <div className="metric-tile accent-top-cyan">
                <div className="metric-label">HTML + Content Added</div>
                <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                  +{htmlContentCount}
                </div>
                <div className="metric-sub">Full 55f Combined model when DOM intact</div>
              </div>
            </div>
          </div>
        </section>
      ) : (
        <section className="grid-2" style={{ marginBottom: '22px' }}>
          <div className="saas-card">
            <div className="card-heading">
              <SlidersHorizontal size={15} aria-hidden="true" />
              <span>Ternary UCI Encoding Legend</span>
            </div>
            <div className="encoding-list">
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--danger)' }}>-1</span>
                <span>Phishing indicator</span>
              </div>
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--warn)' }}>0</span>
                <span>Suspicious or unknown</span>
              </div>
              <div className="encoding-row">
                <span className="encoding-code" style={{ color: 'var(--teal)' }}>1</span>
                <span>Legitimate</span>
              </div>
            </div>
          </div>

          <div className="saas-card">
            <div className="card-heading">
              <Globe size={15} aria-hidden="true" />
              <span>Legacy Rollback Split (url11)</span>
            </div>
            <div className="grid-2" style={{ gap: '12px' }}>
              <div className="metric-tile accent-top-teal">
                <div className="metric-label">URL-Extractable (url11)</div>
                <div className="metric-value" style={{ color: 'var(--teal)' }}>
                  {uciUrlCount}
                </div>
                <div className="metric-sub">Used in legacy url11 rollback</div>
              </div>
              <div className="metric-tile accent-top-cyan">
                <div className="metric-label">External Excluded</div>
                <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                  {uciExternalCount}
                </div>
                <div className="metric-sub">Not used by url11 model</div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Search & Filter Controls */}
      <section className="saas-card filter-toolbar">
        <div className="search-input-wrap">
          <Search size={16} className="search-input-icon" aria-hidden="true" />
          <input
            type="text"
            className="search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search features by name or description..."
            aria-label="Search features"
          />
        </div>

        <div className="filter-group">
          <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Category:</span>
          {['All', ...activeCategories].map((cat) => (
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
            <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Scope:</span>
            <button
              type="button"
              className={`filter-pill ${scopeFilter === 'all' ? 'active' : ''}`}
              onClick={() => setScopeFilter('all')}
            >
              All ({totalCount})
            </button>
            {schemaView === 'production' ? (
              <>
                <button
                  type="button"
                  className={`filter-pill ${scopeFilter === 'fallback' ? 'active' : ''}`}
                  onClick={() => setScopeFilter('fallback')}
                >
                  23f Fallback + 55f Combined ({fallbackCount})
                </button>
                <button
                  type="button"
                  className={`filter-pill ${scopeFilter === 'combined_only' ? 'active' : ''}`}
                  onClick={() => setScopeFilter('combined_only')}
                >
                  55f Combined HTML/Content Only ({htmlContentCount})
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className={`filter-pill ${scopeFilter === 'url' ? 'active' : ''}`}
                  onClick={() => setScopeFilter('url')}
                >
                  URL-Extractable ({uciUrlCount})
                </button>
                <button
                  type="button"
                  className={`filter-pill ${scopeFilter === 'external' ? 'active' : ''}`}
                  onClick={() => setScopeFilter('external')}
                >
                  External Required ({uciExternalCount})
                </button>
              </>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Showing {activeList.length} of {totalCount}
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
      {activeList.length === 0 ? (
        <div className="saas-card">
          <p style={{ fontSize: '14px', color: 'var(--text-secondary)', marginBottom: '12px' }}>
            No features match your current search or filter criteria.
          </p>
          <button type="button" className="btn-secondary" onClick={resetFilters}>
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reset Filters</span>
          </button>
        </div>
      ) : schemaView === 'production' ? (
        <section className="grid-2">
          {filteredProduction.map((feat) => (
            <article key={feat.name} className="saas-card glass-hover feature-doc-card">
              <div className="feature-doc-header">
                <div style={{ minWidth: 0 }}>
                  <div className="mono" style={{ fontSize: '15px', fontWeight: 700, overflowWrap: 'anywhere' }}>
                    {feat.name}
                  </div>
                  <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '2px' }}>
                    {feat.category} · {feat.type}
                  </div>
                </div>

                {feat.inFallback ? (
                  <span className="tag teal">
                    <CheckCircle2 size={11} aria-hidden="true" /> 23f Fallback + 55f Combined
                  </span>
                ) : (
                  <span className="tag cyan">
                    <Globe size={11} aria-hidden="true" /> 55f Combined Only
                  </span>
                )}
              </div>

              <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
                {feat.description}
              </p>
            </article>
          ))}
        </section>
      ) : (
        <section className="grid-2">
          {filteredUci.map((feat) => (
            <article key={feat.name} className="saas-card glass-hover feature-doc-card">
              <div className="feature-doc-header">
                <div style={{ minWidth: 0 }}>
                  <div className="mono" style={{ fontSize: '15px', fontWeight: 700, overflowWrap: 'anywhere' }}>
                    {feat.name}
                  </div>
                  <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '2px' }}>
                    {feat.category}
                  </div>
                </div>

                {feat.urlExtractable ? (
                  <span className="tag teal">
                    <CheckCircle2 size={11} aria-hidden="true" /> url11 Active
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
                  <span className="encoding-code" style={{ color: 'var(--danger)' }}>-1</span>
                  <span>{feat.meaningNeg1}</span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--warn)' }}>0</span>
                  <span>{feat.meaningZero}</span>
                </div>
                <div className="encoding-row">
                  <span className="encoding-code" style={{ color: 'var(--teal)' }}>1</span>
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
