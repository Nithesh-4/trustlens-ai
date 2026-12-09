const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed: ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => request('/health'),
  searchCompanies: (q = '') => request(`/companies/search?q=${encodeURIComponent(q)}`),
  marketOverview: () => request('/market/overview'),
  getResearch: (symbol, refresh = false) =>
    request(`/research/${encodeURIComponent(symbol)}?refresh=${refresh}`),
  runResearch: (symbol) =>
    request(`/research/${encodeURIComponent(symbol)}`, { method: 'POST' }),
  forecastHistory: (symbol) =>
    request(`/forecasts/history${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''}`),
  securityEvents: (symbol) =>
    request(`/security/events${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ''}`),
  runShockLab: (payload) =>
    request('/shock-lab/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadShockDocument: (formData) =>
    request('/shock-lab/upload', {
      method: 'POST',
      body: formData,
    }),
  getPortfolio: () => request('/portfolio'),
  tradePortfolio: (payload) =>
    request('/portfolio/trade', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateRiskLimits: (limits) =>
    request('/portfolio/risk-limits', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(limits),
    }),
};
