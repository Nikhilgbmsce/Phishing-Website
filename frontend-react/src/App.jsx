import { Component, lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes, Navigate } from 'react-router-dom';
import Layout from './components/Layout';
import { ErrorCard, LoadingCard } from './components/ApiStatusBanner';
import { PredictionProvider } from './context/PredictionContext';
import { checkHealth, getModels } from './services/api';

class RouteErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      errorMessage: error?.message || 'Unexpected rendering error in view.',
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <ErrorCard
          title="Page Render Error"
          message={this.state.errorMessage}
          onRetry={() => this.setState({ hasError: false, errorMessage: '' })}
        />
      );
    }
    return this.props.children;
  }
}

const HomePage = lazy(() => import('./pages/HomePage'));
const AnalyzerPage = lazy(() => import('./pages/AnalyzerPage'));
const DashboardPage = lazy(() => import('./pages/DashboardPage'));
const ExplainabilityPage = lazy(() => import('./pages/ExplainabilityPage'));
const FeaturesPage = lazy(() => import('./pages/FeaturesPage'));

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState(null);

  const [modelsData, setModelsData] = useState(null);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState(null);

  const fetchHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await checkHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(err.message);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const fetchModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const data = await getModels();
      setModelsData(data);
    } catch (err) {
      setModelsData(null);
      setModelsError(err.message);
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const retryAll = useCallback(() => {
    fetchHealth();
    fetchModels();
  }, [fetchHealth, fetchModels]);

  useEffect(() => {
    fetchHealth();
    fetchModels();
  }, [fetchHealth, fetchModels]);

  return (
    <PredictionProvider>
      <BrowserRouter>
        <Layout
          health={health}
          healthLoading={healthLoading}
          healthError={healthError}
          onRetryHealth={retryAll}
        >
          <RouteErrorBoundary>
            <Suspense fallback={<LoadingCard message="Loading view..." />}>
              <Routes>
              <Route
                path="/"
                element={
                  <HomePage
                    health={health}
                    healthLoading={healthLoading}
                    healthError={healthError}
                    modelsData={modelsData}
                    modelsLoading={modelsLoading}
                    modelsError={modelsError}
                    onRetry={retryAll}
                  />
                }
              />
              <Route
                path="/analyzer"
                element={
                  <AnalyzerPage
                    health={health}
                    healthError={healthError}
                    onRetryHealth={fetchHealth}
                  />
                }
              />
              <Route
                path="/dashboard"
                element={
                  <DashboardPage
                    modelsData={modelsData}
                    modelsLoading={modelsLoading}
                    modelsError={modelsError}
                    onRetryModels={fetchModels}
                  />
                }
              />
              <Route
                path="/explainability"
                element={
                  <ExplainabilityPage
                    health={health}
                    healthLoading={healthLoading}
                    healthError={healthError}
                    onRetryHealth={fetchHealth}
                  />
                }
              />
              <Route
                path="/features"
                element={
                  <FeaturesPage
                    health={health}
                    healthError={healthError}
                    onRetryHealth={fetchHealth}
                  />
                }
              />
              <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Suspense>
          </RouteErrorBoundary>
        </Layout>
      </BrowserRouter>
    </PredictionProvider>
  );
}
