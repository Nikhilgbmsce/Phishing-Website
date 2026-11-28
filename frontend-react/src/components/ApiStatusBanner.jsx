import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react';

export function LoadingCard({ message = 'Loading data from Flask ML backend...' }) {
  return (
    <div className="state-box" role="status">
      <div className="state-row" style={{ color: 'var(--cyan)' }}>
        <Loader2 size={18} className="spin" />
        <span>{message}</span>
      </div>
    </div>
  );
}

export function ErrorCard({ title = 'Backend Connection Error', message, onRetry }) {
  return (
    <div className="state-box error" role="alert">
      <div className="state-row" style={{ color: 'var(--danger)' }}>
        <AlertTriangle size={18} />
        <span>{title}</span>
      </div>
      <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>{message}</p>
      {onRetry && (
        <button type="button" className="btn-secondary" onClick={onRetry}>
          <RefreshCw size={14} />
          <span>Retry Connection</span>
        </button>
      )}
    </div>
  );
}
