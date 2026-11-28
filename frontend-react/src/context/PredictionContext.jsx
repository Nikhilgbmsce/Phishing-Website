import { createContext, useCallback, useContext, useState } from 'react';
import { predictUrl } from '../services/api';

const PredictionContext = createContext(null);

function validateUrlClient(rawUrl) {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return 'Please enter a website URL before analyzing.';
  }
  if (/\s/.test(trimmed)) {
    return 'URL must not contain whitespace.';
  }
  if (!/^https?:\/\//i.test(trimmed)) {
    return 'URL must begin with http:// or https://.';
  }
  try {
    const parsed = new URL(trimmed);
    if (!parsed.hostname) {
      return 'URL must include a valid domain name or IP address.';
    }
  } catch {
    return 'Invalid URL syntax. Example: https://www.google.com';
  }
  return null;
}

function isValidPredictionPayload(data) {
  if (!data || typeof data !== 'object') return false;
  const pPhish = Number(data.phishing_probability);
  const pLegit = Number(data.legitimate_probability);
  if (!Number.isFinite(pPhish) || pPhish < 0 || pPhish > 1) return false;
  if (!Number.isFinite(pLegit) || pLegit < 0 || pLegit > 1) return false;
  if (data.label !== 0 && data.label !== 1) return false;
  if (!Array.isArray(data.feature_details) || data.feature_details.length === 0) return false;
  if (!Array.isArray(data.model_votes) || data.model_votes.length === 0) return false;
  return true;
}

export function PredictionProvider({ children }) {
  const [urlInput, setUrlInput] = useState('https://www.google.com');
  const [latestUrl, setLatestUrl] = useState('');
  const [latestResult, setLatestResult] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);

  const runAnalysis = useCallback(async (targetUrl) => {
    const candidate = (targetUrl ?? '').trim();
    const clientError = validateUrlClient(candidate);

    setLatestResult(null);
    setAnalysisError(null);

    if (clientError) {
      setAnalysisError(clientError);
      return null;
    }

    setAnalyzing(true);
    try {
      const data = await predictUrl(candidate);
      if (!isValidPredictionPayload(data)) {
        throw new Error('Unexpected response structure returned by Flask /predict.');
      }
      setLatestUrl(candidate);
      setLatestResult(data);
      return data;
    } catch (err) {
      setLatestResult(null);
      setAnalysisError(err.message || 'Failed to analyze URL.');
      return null;
    } finally {
      setAnalyzing(false);
    }
  }, []);

  const clearPrediction = useCallback(() => {
    setUrlInput('');
    setLatestUrl('');
    setLatestResult(null);
    setAnalysisError(null);
  }, []);

  return (
    <PredictionContext.Provider
      value={{
        urlInput,
        setUrlInput,
        latestUrl,
        latestResult,
        analyzing,
        analysisError,
        runAnalysis,
        clearPrediction,
      }}
    >
      {children}
    </PredictionContext.Provider>
  );
}

export function usePrediction() {
  const ctx = useContext(PredictionContext);
  if (!ctx) {
    throw new Error('usePrediction must be used inside a PredictionProvider');
  }
  return ctx;
}
