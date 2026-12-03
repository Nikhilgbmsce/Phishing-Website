import { createContext, useCallback, useContext, useRef, useState } from 'react';
import { predictUrl } from '../services/api';

const PredictionContext = createContext(null);

export const INITIAL_ANALYSIS_STEPS = [
  { id: 'validating', label: 'Validating URL', status: 'pending' },
  { id: 'connecting', label: 'Connecting to website', status: 'pending' },
  { id: 'retrieving', label: 'Retrieving webpage HTML', status: 'pending' },
  { id: 'extracting', label: 'Extracting HTML features', status: 'pending' },
  { id: 'analyzing_ml', label: 'Performing phishing analysis', status: 'pending' },
  { id: 'displaying', label: 'Displaying results', status: 'pending' },
];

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
  if (!Number.isFinite(pPhish) || pPhish < 0 || pPhish > 100) return false;
  if (!Number.isFinite(pLegit) || pLegit < 0 || pLegit > 100) return false;
  const cls = data.predicted_class ?? data.label;
  if (cls !== 0 && cls !== 1) return false;
  if (!Array.isArray(data.feature_details) || data.feature_details.length === 0) return false;
  if (!Array.isArray(data.model_votes) || data.model_votes.length === 0) return false;
  return true;
}

function buildSteps(overrides) {
  return INITIAL_ANALYSIS_STEPS.map((step) => ({
    ...step,
    status: overrides[step.id] || 'pending',
  }));
}

function deriveHtmlStepStates(htmlData, htmlErr) {
  if (htmlErr || !htmlData) {
    return {
      connecting: 'failed',
      retrieving: 'skipped',
      extracting: 'skipped',
    };
  }
  switch (htmlData.inspection_status) {
    case 'success':
      return {
        connecting: 'done',
        retrieving: 'done',
        extracting: 'done',
      };
    case 'unsupported_content':
    case 'extraction_failed':
      return {
        connecting: htmlData.website_accessible ? 'done' : 'failed',
        retrieving: htmlData.website_accessible ? 'failed' : 'skipped',
        extracting: 'failed',
      };
    case 'blocked':
      return {
        connecting: 'blocked',
        retrieving: 'skipped',
        extracting: 'skipped',
      };
    default:
      return {
        connecting: 'failed',
        retrieving: 'skipped',
        extracting: 'skipped',
      };
  }
}

export function PredictionProvider({ children }) {
  const [urlInput, setUrlInput] = useState('https://www.google.com');
  const [latestUrl, setLatestUrl] = useState('');
  const [latestResult, setLatestResult] = useState(null);
  const [websiteAnalysis, setWebsiteAnalysis] = useState(null);
  const [websiteAnalysisError, setWebsiteAnalysisError] = useState(null);
  const [analysisSteps, setAnalysisSteps] = useState([]);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);
  const activeRequestId = useRef(0);

  const runAnalysis = useCallback(async (targetUrl) => {
    const reqId = ++activeRequestId.current;
    const candidate = (targetUrl ?? '').trim();

    setLatestResult(null);
    setWebsiteAnalysis(null);
    setWebsiteAnalysisError(null);
    setAnalysisError(null);
    setAnalysisSteps(buildSteps({ validating: 'active' }));

    const clientError = validateUrlClient(candidate);
    if (clientError) {
      setAnalysisSteps(
        buildSteps({
          validating: 'failed',
          connecting: 'skipped',
          retrieving: 'skipped',
          extracting: 'skipped',
          analyzing_ml: 'skipped',
          displaying: 'skipped',
        })
      );
      setAnalysisError(clientError);
      return null;
    }

    setAnalyzing(true);
    setAnalysisSteps(
      buildSteps({
        validating: 'done',
        connecting: 'active',
        retrieving: 'pending',
        extracting: 'pending',
        analyzing_ml: 'active',
        displaying: 'pending',
      })
    );

    const progressTimer = setTimeout(() => {
      if (activeRequestId.current !== reqId) return;
      setAnalysisSteps((prev) =>
        prev.map((s) => {
          if (s.id === 'connecting' && s.status === 'active') return { ...s, status: 'active' };
          if (s.id === 'retrieving' && s.status === 'pending') return { ...s, status: 'active' };
          return s;
        })
      );
    }, 350);

    try {
      const res = await predictUrl(candidate, { includeHtml: true });
      if (activeRequestId.current !== reqId) return null;

      if (!isValidPredictionPayload(res)) {
        throw new Error('Unexpected response structure returned by Flask /predict.');
      }

      const htmlData = res.website_analysis || res.html_inspection_evidence || null;
      const htmlErr = htmlData ? null : new Error('HTML evidence unavailable');

      setLatestUrl(candidate);
      setLatestResult(res);
      setWebsiteAnalysis(htmlData);
      setWebsiteAnalysisError(htmlData?.scan_error || null);

      const htmlStates = deriveHtmlStepStates(htmlData, htmlErr);
      setAnalysisSteps(
        buildSteps({
          validating: 'done',
          ...htmlStates,
          analyzing_ml: 'done',
          displaying: 'done',
        })
      );
      return res;
    } catch (err) {
      if (activeRequestId.current !== reqId) return null;
      setLatestResult(null);
      setWebsiteAnalysis(null);
      setWebsiteAnalysisError(null);
      setAnalysisError(err.message || 'Failed to analyze URL.');
      setAnalysisSteps((prev) =>
        prev.map((s) =>
          s.id === 'analyzing_ml' || s.id === 'displaying' ? { ...s, status: 'failed' } : s
        )
      );
      return null;
    } finally {
      clearTimeout(progressTimer);
      if (activeRequestId.current === reqId) {
        setAnalyzing(false);
      }
    }
  }, []);

  const clearPrediction = useCallback(() => {
    activeRequestId.current += 1;
    setUrlInput('');
    setLatestUrl('');
    setLatestResult(null);
    setWebsiteAnalysis(null);
    setWebsiteAnalysisError(null);
    setAnalysisSteps([]);
    setAnalysisError(null);
    setAnalyzing(false);
  }, []);

  return (
    <PredictionContext.Provider
      value={{
        urlInput,
        setUrlInput,
        latestUrl,
        latestResult,
        websiteAnalysis,
        websiteAnalysisError,
        analysisSteps,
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
