import Navbar from './Navbar';
import Footer from './Footer';

export default function Layout({
  children,
  health,
  healthLoading,
  healthError,
  onRetryHealth,
}) {
  return (
    <div className="app-shell">
      <Navbar
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        onRetryHealth={onRetryHealth}
      />
      <main className="main-content">{children}</main>
      <Footer health={health} />
    </div>
  );
}
