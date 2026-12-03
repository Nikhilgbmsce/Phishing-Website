import { useMemo, useState } from 'react';
import { SlidersHorizontal, Search, CheckCircle2, Globe, RotateCcw, ShieldAlert } from 'lucide-react';
import {
  COMBINED_FEATURES,
  COMBINED_FEATURE_CATEGORIES,
} from '../data/combinedFeatures';
import { ErrorCard } from '../components/ApiStatusBanner';
import '../styles/phase3.css';

const DOMAIN_LEXICAL_SET = new Set([
  'tld_length',
  'domain_digit_ratio',
  'domain_shannon_entropy',
]);

export default function FeaturesPage({ healthError, onRetryHealth }) {
  const [schemaView, setSchemaView] = useState('combined'); // combined | fallback
  const [query, setQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [scopeFilter, setScopeFilter] = useState('all'); // all | fallback | combined_only

  const fallbackFeatures = useMemo(
    () => COMBINED_FEATURES.filter((f) => f.inFallback),
    []
  );

  const baseFeatures = schemaView === 'combined' ? COMBINED_FEATURES : fallbackFeatures;

  const filteredFeatures = useMemo(() => {
    const q = query.trim().toLowerCase();
    return baseFeatures.filter((f) => {
      if (schemaView === 'combined') {
        if (selectedCategory !== 'All' && f.category !== selectedCategory) return false;
        if (scopeFilter === 'fallback' && !f.inFallback) return false;
        if (scopeFilter === 'combined_only' && f.inFallback) return false;
      } else {
        if (selectedCategory === 'URL Lexical' && DOMAIN_LEXICAL_SET.has(f.name)) return false;
        if (selectedCategory === 'Domain Lexical' && !DOMAIN_LEXICAL_SET.has(f.name)) return false;
      }
      if (!q) return true;
      return (
        f.name.toLowerCase().includes(q) ||
        f.description.toLowerCase().includes(q) ||
        f.category.toLowerCase().includes(q)
      );
    });
  }, [baseFeatures, schemaView, query, selectedCategory, scopeFilter]);

  const fallbackCount = fallbackFeatures.length;
  const domainLexicalCount = fallbackFeatures.filter((f) => DOMAIN_LEXICAL_SET.has(f.name)).length;
  const urlOnlyCount = fallbackCount - domainLexicalCount;
  const htmlStructureCount = COMBINED_FEATURES.filter((f) => f.category === 'HTML Structure').length;
  const contentCount = COMBINED_FEATURES.filter((f) => f.category === 'Page Content').length;
  const htmlContentCount = htmlStructureCount + contentCount;

  const activeCategories =
    schemaView === 'combined'
      ? COMBINED_FEATURE_CATEGORIES
      : ['URL Lexical', 'Domain Lexical'];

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
          <span>Production Schema · 55f Combined &amp; 23f URL-Only Fallback</span>
        </div>
        <h1 className="page-title">
          Feature <span>Explorer</span>
        </h1>
        <p className="page-subtitle">
          {schemaView === 'combined'
            ? 'Combined Production Schema (55 features): 20 URL features, 3 domain lexical features, 23 HTML structure features, and 9 website content features.'
            : 'URL-Only Fallback Schema (23 features): 20 URL lexical features + 3 domain lexical features evaluated with zero webpage HTML fetching.'}
        </p>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', marginTop: '14px' }}>
          <button
            type="button"
            className={`filter-pill ${schemaView === 'combined' ? 'active' : ''}`}
            onClick={() => switchSchema('combined')}
          >
            Combined Production Schema ({COMBINED_FEATURES.length} Features)
          </button>
          <button
            type="button"
            className={`filter-pill ${schemaView === 'fallback' ? 'active' : ''}`}
            onClick={() => switchSchema('fallback')}
          >
            URL-Only Fallback Schema ({fallbackCount} Features)
          </button>
        </div>
      </div>

      {healthError && (
        <div style={{ marginBottom: '20px' }}>
          <ErrorCard
            title="Live Backend Schema Notice"
            message={`${healthError} Showing production feature schema catalog.`}
            onRetry={onRetryHealth}
          />
        </div>
      )}

      {/* Production Schema Breakdown */}
      <section className="grid-2" style={{ marginBottom: '22px' }}>
        <div className="saas-card">
          <div className="card-heading">
            <SlidersHorizontal size={15} aria-hidden="true" />
            <span>Combined Production Schema – 55 Features</span>
          </div>
          <div className="encoding-list">
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                {urlOnlyCount}
              </span>
              <span>URL features (lexical length, delimiters, scheme, IP, shorteners, entropy)</span>
            </div>
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--teal)' }}>
                {domainLexicalCount}
              </span>
              <span>Domain lexical features (TLD length, host digit ratio, domain entropy)</span>
            </div>
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--cyan)' }}>
                {htmlStructureCount}
              </span>
              <span>HTML structure features (forms, iframes, links, scripts, hidden DOM, meta redirect)</span>
            </div>
            <div className="encoding-row">
              <span className="encoding-code" style={{ color: 'var(--text)' }}>
                {contentCount}
              </span>
              <span>Website content features (title matching, phishing keywords, visible text, buttons, images)</span>
            </div>
          </div>
        </div>

        <div className="saas-card">
          <div className="card-heading">
            <ShieldAlert size={15} aria-hidden="true" />
            <span>URL-Only Fallback Schema – {fallbackCount} Features</span>
          </div>
          <div className="grid-2" style={{ gap: '12px', marginBottom: '12px' }}>
            <div className="metric-tile accent-top-teal">
              <div className="metric-label">Fallback Features</div>
              <div className="metric-value" style={{ color: 'var(--teal)' }}>
                {fallbackCount}
              </div>
              <div className="metric-sub">{urlOnlyCount} URL + {domainLexicalCount} Domain Lexical</div>
            </div>
            <div className="metric-tile accent-top-cyan">
              <div className="metric-label">Combined HTML + Content</div>
              <div className="metric-value" style={{ color: 'var(--cyan)' }}>
                +{htmlContentCount}
              </div>
              <div className="metric-sub">23 HTML + 9 Content added in 55f model</div>
            </div>
          </div>
          <p style={{ fontSize: '12.5px', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            <strong>When Fallback Is Selected:</strong> Automatically activated (threshold{' '}
            <span className="mono">0.65</span>) whenever webpage HTML is blocked, times out, fails SSRF
            network safety checks, returns non-HTML MIME content, has an empty/incomplete client-rendered SPA
            DOM shell, or when HTML inspection is skipped.
          </p>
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
            placeholder="Search production features by name or description..."
            aria-label="Search production features"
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
          {schemaView === 'combined' ? (
            <div className="filter-group">
              <span style={{ fontSize: '12px', color: 'var(--muted)' }}>Model Scope:</span>
              <button
                type="button"
                className={`filter-pill ${scopeFilter === 'all' ? 'active' : ''}`}
                onClick={() => setScopeFilter('all')}
              >
                All Combined ({COMBINED_FEATURES.length})
              </button>
              <button
                type="button"
                className={`filter-pill ${scopeFilter === 'fallback' ? 'active' : ''}`}
                onClick={() => setScopeFilter('fallback')}
              >
                Shared with 23f Fallback ({fallbackCount})
              </button>
              <button
                type="button"
                className={`filter-pill ${scopeFilter === 'combined_only' ? 'active' : ''}`}
                onClick={() => setScopeFilter('combined_only')}
              >
                55f HTML &amp; Content Only ({htmlContentCount})
              </button>
            </div>
          ) : (
            <div className="filter-group">
              <span className="tag teal">Showing URL-Only Fallback Model Schema (23 Features)</span>
            </div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Showing {filteredFeatures.length} of {baseFeatures.length}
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
            No production features match your current search or filter criteria.
          </p>
          <button type="button" className="btn-secondary" onClick={resetFilters}>
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reset Filters</span>
          </button>
        </div>
      ) : (
        <section className="grid-2">
          {filteredFeatures.map((feat) => {
            const groupLabel = DOMAIN_LEXICAL_SET.has(feat.name)
              ? 'Domain Lexical'
              : feat.category === 'URL & Domain'
              ? 'URL Lexical'
              : feat.category;
            return (
              <article key={feat.name} className="saas-card glass-hover feature-doc-card">
                <div className="feature-doc-header">
                  <div style={{ minWidth: 0 }}>
                    <div className="mono" style={{ fontSize: '15px', fontWeight: 700, overflowWrap: 'anywhere' }}>
                      {feat.name}
                    </div>
                    <div style={{ fontSize: '11.5px', color: 'var(--muted)', marginTop: '2px' }}>
                      {groupLabel} · {feat.type}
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
            );
          })}
        </section>
      )}
    </div>
  );
}
