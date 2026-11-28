import { useState } from 'react';
import { NavLink, Link } from 'react-router-dom';
import {
  ShieldCheck,
  Home,
  Search,
  BarChart3,
  Brain,
  SlidersHorizontal,
  Menu,
  X,
  RefreshCw,
} from 'lucide-react';
import './Navbar.css';

const NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home },
  { to: '/analyzer', label: 'URL Analyzer', icon: Search },
  { to: '/dashboard', label: 'Model Dashboard', icon: BarChart3 },
  { to: '/explainability', label: 'Explainable AI', icon: Brain },
  { to: '/features', label: 'Feature Explorer', icon: SlidersHorizontal },
];

export default function Navbar({ health, healthLoading, healthError, onRetryHealth }) {
  const [menuOpen, setMenuOpen] = useState(false);

  const pillClass = healthLoading
    ? 'api-pill'
    : healthError
    ? 'api-pill offline'
    : 'api-pill online';

  const pillText = healthLoading
    ? 'Checking API...'
    : healthError
    ? 'API Offline'
    : `API Online · ${health?.best_model || 'Ready'}`;

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <Link to="/" className="brand" onClick={() => setMenuOpen(false)}>
          <div className="brand-icon" aria-hidden="true">
            <ShieldCheck size={20} strokeWidth={2.4} />
          </div>
          <div>
            <div className="brand-title">
              Phish<span>Guard</span> AI
            </div>
            <div className="brand-sub">Threat Intelligence &amp; XAI</div>
          </div>
        </Link>

        <nav className="nav-links" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={15} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="nav-actions">
          <button
            type="button"
            className={pillClass}
            onClick={onRetryHealth}
            aria-label={
              healthError
                ? `Backend API offline: ${healthError}. Click to retry.`
                : `Backend API online. Primary model: ${health?.best_model || 'Ready'}`
            }
            title={
              healthError
                ? `${healthError} Click to retry.`
                : `Connected to Flask backend (${health?.models_loaded ?? 0} models loaded)`
            }
          >
            <span className="api-dot" aria-hidden="true" />
            <span className="api-pill-text">{pillText}</span>
            {healthError && <RefreshCw size={12} aria-hidden="true" />}
          </button>

          <button
            type="button"
            className="mobile-toggle"
            onClick={() => setMenuOpen((prev) => !prev)}
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-drawer"
          >
            {menuOpen ? <X size={20} aria-hidden="true" /> : <Menu size={20} aria-hidden="true" />}
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav id="mobile-nav-drawer" className="mobile-drawer" aria-label="Mobile navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={() => setMenuOpen(false)}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={16} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
}
