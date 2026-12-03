import axios from 'axios';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
});

/**
 * Normalize Axios errors into readable Error objects.
 */
function formatApiError(error, fallbackMessage) {
  if (error.response) {
    const serverMsg = error.response.data?.error || error.response.data?.message;
    return new Error(serverMsg || `${fallbackMessage} (HTTP ${error.response.status})`);
  }
  if (error.request) {
    return new Error(
      `Unable to reach Flask backend at ${API_BASE_URL}. Ensure the Python server is running.`
    );
  }
  return new Error(error.message || fallbackMessage);
}

/**
 * GET /health
 * Returns: { status, message, pipeline_mode, feature_count, feature_names, best_model, shap_ready, shap_model, models_loaded }
 */
export async function checkHealth() {
  try {
    const { data } = await apiClient.get('/health');
    return data;
  } catch (error) {
    throw formatApiError(error, 'Failed to check backend health');
  }
}

/**
 * GET /models
 * Returns: { pipeline_mode, best_model, selection_criterion, dataset_samples, train_samples, test_samples, feature_count, feature_names, models }
 */
export async function getModels() {
  try {
    const { data } = await apiClient.get('/models');
    return data;
  } catch (error) {
    throw formatApiError(error, 'Failed to fetch model metadata');
  }
}

/**
 * POST /predict (URL mode)
 * Payload: { url, include_html? }
 * Returns: { pipeline_mode, best_model, phishing_probability, legitimate_probability, label, prediction, model_votes, shap_values, base_value, shap_model, feature_count, features, feature_values, feature_details, extraction_summary, website_analysis? }
 */
export async function predictUrl(url, options = { includeHtml: true }) {
  try {
    const includeHtml = options.includeHtml !== false;
    const payload = { url, include_html: includeHtml };
    const { data } = await apiClient.post('/predict', payload, { timeout: 25000 });
    return data;
  } catch (error) {
    throw formatApiError(error, 'Prediction request failed');
  }
}

/**
 * POST /analyze-website
 * Payload: { url }
 * Returns structured SSRF-safe website accessibility, HTTP status, redirects,
 * extracted HTML features, explanations, and security indicators.
 */
export async function analyzeWebsite(url) {
  try {
    const { data } = await apiClient.post('/analyze-website', { url }, { timeout: 22000 });
    return data;
  } catch (error) {
    throw formatApiError(error, 'Website HTML analysis request failed');
  }
}

/**
 * POST /predict (direct feature vector mode)
 * Payload: { [featureName]: -1 | 0 | 1 }
 */
export async function predictFeatures(features) {
  try {
    const { data } = await apiClient.post('/predict', features);
    return data;
  } catch (error) {
    throw formatApiError(error, 'Feature prediction request failed');
  }
}

export default apiClient;
