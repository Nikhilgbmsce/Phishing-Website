import { memo, useState } from 'react';
import {
  Globe,
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Lock,
  ChevronDown,
  ChevronUp,
  Info,
  ArrowRightLeft,
} from 'lucide-react';

function resolveInspectionOutcome(websiteAnalysis, websiteAnalysisError) {
  if (websiteAnalysisError || !websiteAnalysis) {
    return {
      kind: 'inaccessible',
      badge: 'Website Inaccessible',
      badgeClass: 'danger',
      title: 'Website Inaccessible',
      message:
        websiteAnalysisError ||
        'Could not reach the HTML inspection endpoint. URL-based ML analysis completed independently.',
    };
  }

  switch (websiteAnalysis.inspection_status) {
    case 'success':
      return {
        kind: 'success',
        badge: 'Website Successfully Inspected',
        badgeClass: 'teal',
        title: 'Website Successfully Inspected',
        message: websiteAnalysis.status_message,
      };
    case 'unsupported_content':
    case 'extraction_failed':
      return {
        kind: 'extraction_failed',
        badge: 'HTML Extraction Failed',
        badgeClass: 'suspect',
        title: 'HTML Extraction Failed',
        message: websiteAnalysis.status_message || websiteAnalysis.scan_error,
      };
    case 'blocked':
      return {
        kind: 'inaccessible',
        badge: 'SSRF Protection Blocked',
        badgeClass: 'danger',
        title: 'Website Inaccessible (Blocked by SSRF Protection)',
        message: websiteAnalysis.status_message || websiteAnalysis.scan_error,
      };
    default:
      return {
        kind: 'inaccessible',
        badge: 'Website Inaccessible',
        badgeClass: 'danger',
        title: 'Website Inaccessible',
        message:
          websiteAnalysis.status_message ||
          websiteAnalysis.scan_error ||
          'Target website could not be reached within safety timeouts.',
      };
  }
}

function getSeverityStyle(severity) {
  if (severity === 'warning') {
    return { cls: 'danger', color: 'var(--danger)', Icon: ShieldAlert, tag: 'Elevated Signal' };
  }
  if (severity === 'caution') {
    return { cls: 'suspect', color: 'var(--warn)', Icon: AlertTriangle, tag: 'Contextual Signal' };
  }
  return { cls: 'safe', color: 'var(--cyan)', Icon: Info, tag: 'Observation' };
}

function WebsiteHtmlAnalysis({ websiteAnalysis, websiteAnalysisError }) {
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  if (!websiteAnalysis && !websiteAnalysisError) {
    return null;
  }

  const outcome = resolveInspectionOutcome(websiteAnalysis, websiteAnalysisError);
  const features = websiteAnalysis?.html_features;
  const forms = features?.forms || {};
  const iframes = features?.iframes || {};
  const hyperlinks = features?.hyperlinks || {};
  const scripts = features?.scripts || {};
  const pageInfo = features?.page_info || {};
  const securityFlags = features?.security_flags || {};
  const redirects = websiteAnalysis?.redirects || { count: 0, chain: [] };
  const indicators = Array.isArray(websiteAnalysis?.security_indicators)
    ? websiteAnalysis.security_indicators
    : [];
  const explanations = Array.isArray(websiteAnalysis?.feature_explanations)
    ? websiteAnalysis.feature_explanations
    : [];

  const summaryStats = [
    {
      label: 'Forms Detected',
      value: forms.total_forms ?? 0,
      hint: `${forms.empty_form_actions ?? 0} empty action · ${forms.hidden_fields ?? 0} hidden inputs`,
      warn: (forms.external_form_actions ?? 0) > 0,
    },
    {
      label: 'Password Fields',
      value: forms.password_fields ?? 0,
      hint:
        (forms.password_fields ?? 0) > 0
          ? `${forms.forms_with_password ?? 0} login form(s) present`
          : 'No password inputs found',
      warn: (forms.password_fields ?? 0) > 0 && (forms.external_form_actions ?? 0) > 0,
    },
    {
      label: 'External Form Actions',
      value: forms.external_form_actions ?? 0,
      hint: `${forms.suspicious_form_actions ?? 0} suspicious form destination(s)`,
      warn: (forms.external_form_actions ?? 0) > 0 || (forms.suspicious_form_actions ?? 0) > 0,
    },
    {
      label: 'Iframes',
      value: iframes.total_iframes ?? 0,
      hint: `${iframes.external_iframes ?? 0} external · ${iframes.suspicious_iframes ?? 0} unusual/hidden`,
      warn: (iframes.suspicious_iframes ?? 0) > 0,
    },
    {
      label: 'External Links',
      value: hyperlinks.external_links ?? 0,
      hint: `${hyperlinks.total_links ?? 0} total · ${hyperlinks.empty_links ?? 0} empty · ${hyperlinks.suspicious_links ?? 0} suspicious`,
      warn: (hyperlinks.suspicious_links ?? 0) > 0,
    },
    {
      label: 'External Scripts',
      value: scripts.external_scripts ?? 0,
      hint: `${scripts.total_scripts ?? 0} total (${scripts.inline_scripts ?? 0} inline · ${scripts.unrelated_domain_scripts ?? 0} unrelated)`,
      warn: (scripts.unrelated_domain_scripts ?? 0) >= 6,
    },
    {
      label: 'External Resources',
      value: pageInfo.external_resources ?? 0,
      hint: `${pageInfo.image_count ?? 0} images · ${pageInfo.button_count ?? 0} buttons`,
      warn: Boolean(securityFlags.excessive_external_resources),
    },
    {
      label: 'Hidden Elements',
      value: pageInfo.hidden_elements ?? 0,
      hint: `${forms.email_fields ?? 0} email · ${forms.text_fields ?? 0} text inputs`,
      warn: false,
    },
  ];

  return (
    <div className="saas-card fade-up" style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
      {/* Header Row */}
      <div className="html-header-row">
        <div className="card-heading" style={{ marginBottom: 0 }}>
          <Globe size={15} aria-hidden="true" />
          <span>Website HTML Analysis (Evidence Layer)</span>
        </div>

        <span
          className={`tag ${
            outcome.badgeClass === 'teal'
              ? 'teal'
              : outcome.badgeClass === 'danger'
              ? 'danger'
              : ''
          }`}
          style={
            outcome.badgeClass === 'suspect'
              ? { color: 'var(--warn)', borderColor: 'rgba(255, 165, 2, 0.4)' }
              : undefined
          }
        >
          {outcome.kind === 'success' ? (
            <CheckCircle2 size={12} aria-hidden="true" />
          ) : outcome.kind === 'extraction_failed' ? (
            <AlertTriangle size={12} aria-hidden="true" />
          ) : (
            <XCircle size={12} aria-hidden="true" />
          )}
          {outcome.badge}
        </span>
      </div>

      {/* Accessibility / HTTP / Redirect Metadata Bar */}
      <div className="html-meta-grid">
        <div className="metric-tile">
          <div className="metric-label">Website Accessibility</div>
          <div
            className="metric-value"
            style={{
              fontSize: '15px',
              color: websiteAnalysis?.website_accessible ? 'var(--teal)' : 'var(--danger)',
            }}
          >
            {websiteAnalysis?.website_accessible ? 'Accessible' : 'Inaccessible'}
          </div>
        </div>

        <div className="metric-tile">
          <div className="metric-label">HTTP Status</div>
          <div className="metric-value mono" style={{ fontSize: '15px', color: 'var(--text)' }}>
            {websiteAnalysis?.http_status ?? 'Unavailable'}
          </div>
        </div>

        <div className="metric-tile">
          <div className="metric-label">Redirects Followed</div>
          <div className="metric-value mono" style={{ fontSize: '15px', color: 'var(--cyan)' }}>
            {redirects.count ?? 0}
          </div>
        </div>

        <div className="metric-tile">
          <div className="metric-label">HTML Payload</div>
          <div className="metric-value mono" style={{ fontSize: '15px', color: 'var(--text)' }}>
            {websiteAnalysis?.html_extracted
              ? `${((websiteAnalysis.response_bytes || 0) / 1024).toFixed(1)} KB`
              : websiteAnalysis?.content_type || 'Not Extracted'}
          </div>
        </div>
      </div>

      {/* Distinct Outcome Banner when Failed or Blocked vs Inspected */}
      {outcome.kind !== 'success' ? (
        <div
          className={`verdict-banner ${outcome.kind === 'extraction_failed' ? 'suspect' : 'danger'}`}
          style={{ justifyContent: 'flex-start', textAlign: 'left', marginBottom: 0 }}
          role="status"
        >
          {outcome.kind === 'extraction_failed' ? (
            <AlertTriangle size={18} style={{ flexShrink: 0 }} aria-hidden="true" />
          ) : (
            <ShieldAlert size={18} style={{ flexShrink: 0 }} aria-hidden="true" />
          )}
          <div>
            <div style={{ fontWeight: 700, fontSize: '13.5px' }}>{outcome.title}</div>
            <div style={{ fontSize: '12.5px', fontWeight: 400, color: 'var(--text-secondary)', marginTop: '2px' }}>
              {outcome.message} URL-based ML predictions above remain unaffected and contain zero fabricated HTML values.
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Page Title & Final Destination Info */}
          <div className="html-page-summary">
            <div>
              <div className="metric-label" style={{ marginBottom: '3px' }}>
                Page Title
              </div>
              <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text)', overflowWrap: 'anywhere' }}>
                {websiteAnalysis.page_title || 'No <title> tag detected'}
              </div>
              {websiteAnalysis.meta_description && (
                <p style={{ fontSize: '12px', color: 'var(--muted)', marginTop: '4px' }}>
                  {websiteAnalysis.meta_description}
                </p>
              )}
            </div>

            {websiteAnalysis.final_url &&
              websiteAnalysis.final_url !== websiteAnalysis.normalized_url && (
                <div style={{ paddingTop: '8px', borderTop: '1px solid var(--border)' }}>
                  <div className="metric-label" style={{ marginBottom: '3px' }}>
                    <ArrowRightLeft size={11} style={{ verticalAlign: 'middle', marginRight: '4px' }} aria-hidden="true" />
                    Final URL After Redirects
                  </div>
                  <div className="mono" style={{ fontSize: '12px', color: 'var(--cyan)', overflowWrap: 'anywhere' }}>
                    {websiteAnalysis.final_url}
                  </div>
                </div>
              )}
          </div>

          {/* Core HTML Feature Summary Cards */}
          <div className="html-metrics-grid">
            {summaryStats.map((stat) => (
              <div
                key={stat.label}
                className={`metric-tile ${stat.warn ? 'html-tile-warn' : ''}`}
              >
                <div className="metric-label">{stat.label}</div>
                <div
                  className="metric-value mono"
                  style={{
                    fontSize: '20px',
                    color: stat.warn ? 'var(--warn)' : 'var(--teal)',
                    marginBottom: '4px',
                  }}
                >
                  {stat.value}
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--muted)', lineHeight: 1.4 }}>
                  {stat.hint}
                </div>
              </div>
            ))}
          </div>

          {/* Observed HTML Security Indicators (Facts vs Interpretations) */}
          <div>
            <div className="card-heading" style={{ marginBottom: '10px' }}>
              <Lock size={14} aria-hidden="true" />
              <span>HTML Phishing Indicators &amp; Explanations</span>
            </div>

            <div className="html-indicators-list">
              {indicators.map((ind) => {
                const style = getSeverityStyle(ind.severity);
                const Icon = style.Icon;
                return (
                  <div key={ind.id} className={`html-indicator-card ${style.cls}`}>
                    <div className="html-indicator-top">
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
                        <Icon size={16} color={style.color} style={{ flexShrink: 0 }} aria-hidden="true" />
                        <span style={{ fontWeight: 700, fontSize: '13.5px', color: 'var(--text)' }}>
                          {ind.label}
                        </span>
                      </div>
                      <span className="tag" style={{ fontSize: '10.5px', color: style.color }}>
                        {ind.category} · {style.tag}
                      </span>
                    </div>

                    <p style={{ fontSize: '12.5px', color: 'var(--text-secondary)', marginTop: '6px' }}>
                      <strong style={{ color: 'var(--text)' }}>Observed Fact:</strong> {ind.observed_fact}
                    </p>
                    <p style={{ fontSize: '12px', color: 'var(--muted)', marginTop: '4px' }}>
                      <strong style={{ color: 'var(--text-secondary)' }}>Context:</strong> {ind.interpretation}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Expandable Full HTML Feature & Explanation Breakdown */}
          {explanations.length > 0 && (
            <div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setShowAllFeatures((v) => !v)}
                aria-expanded={showAllFeatures}
              >
                {showAllFeatures ? <ChevronUp size={15} aria-hidden="true" /> : <ChevronDown size={15} aria-hidden="true" />}
                <span>
                  {showAllFeatures
                    ? 'Hide Detailed HTML Feature Values'
                    : `View All Extracted HTML Features & Explanations (${explanations.length})`}
                </span>
              </button>

              {showAllFeatures && (
                <div className="signals-grid" style={{ marginTop: '14px' }}>
                  {explanations.map((item) => (
                    <div key={item.key} className="signal-item" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: '4px' }}>
                      <div style={{ width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                        <span className="signal-name" style={{ fontWeight: 600 }}>
                          {item.label}
                        </span>
                        <span className="signal-badge" style={{ color: 'var(--cyan)' }}>
                          {typeof item.value === 'boolean'
                            ? item.value
                              ? 'Yes'
                              : 'No'
                            : String(item.value)}
                        </span>
                      </div>
                      <span style={{ fontSize: '11.5px', color: 'var(--muted)', lineHeight: 1.45 }}>
                        {item.explanation}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}

      {/* ML Model Independence & Scope Notice */}
      <div
        style={{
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
        <ShieldCheck size={15} color="var(--teal)" style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
        <span>
          {websiteAnalysis?.ml_scope_note ||
            'HTML inspection provides independent domain, form, link, script, and redirect evidence alongside the 55-feature Combined LightGBM and 23-feature URL-Only Fallback LightGBM SHAP explanations.'}
        </span>
      </div>
    </div>
  );
}

export default memo(WebsiteHtmlAnalysis);
