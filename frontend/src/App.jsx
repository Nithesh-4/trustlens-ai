import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  LineChart,
  Scale,
  Target,
  ShieldCheck,
  Wallet,
  Zap,
  Search,
} from 'lucide-react';
import { api } from './api';
import DashboardPage from './pages/DashboardPage';
import CompanyResearchPage from './pages/CompanyResearchPage';
import AiDebatePage from './pages/AiDebatePage';
import ForecastPage from './pages/ForecastPage';
import EvidenceCentrePage from './pages/EvidenceCentrePage';
import PaperPortfolioPage from './pages/PaperPortfolioPage';
import ShockLabPage from './pages/ShockLabPage';

const TABS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'research', label: 'Company Research', icon: LineChart },
  { id: 'debate', label: 'AI Debate', icon: Scale },
  { id: 'forecast', label: 'Forecast', icon: Target },
  { id: 'evidence', label: 'Evidence & Trust Centre', icon: ShieldCheck },
  { id: 'portfolio', label: 'Paper Portfolio', icon: Wallet },
  { id: 'shock', label: 'Shock Lab', icon: Zap },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [selectedSymbol, setSelectedSymbol] = useState('RELIANCE.NS');
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [showDropdown, setShowDropdown] = useState(false);

  const [health, setHealth] = useState(null);
  const [overview, setOverview] = useState(null);
  const [research, setResearch] = useState(null);
  const [loadingResearch, setLoadingResearch] = useState(false);
  const [forecastHistory, setForecastHistory] = useState([]);
  const [securityEvents, setSecurityEvents] = useState([]);
  const [portfolio, setPortfolio] = useState(null);
  const [apiError, setApiError] = useState('');

  const loadInitial = async () => {
    try {
      const [h, ov, pf, fc, se] = await Promise.all([
        api.health(),
        api.marketOverview(),
        api.getPortfolio(),
        api.forecastHistory(),
        api.securityEvents(),
      ]);
      setHealth(h);
      setOverview(ov);
      setPortfolio(pf);
      setForecastHistory(fc.forecasts || []);
      setSecurityEvents(se.events || []);
    } catch (err) {
      setApiError('Unable to reach TrustLens AI backend on port 8000. Start FastAPI server to continue.');
    }
  };

  const loadResearch = async (sym, refresh = false) => {
    setLoadingResearch(true);
    try {
      const data = refresh ? await api.runResearch(sym) : await api.getResearch(sym);
      setResearch(data);
      const [ov, fc, se] = await Promise.all([
        api.marketOverview(),
        api.forecastHistory(),
        api.securityEvents(),
      ]);
      setOverview(ov);
      setForecastHistory(fc.forecasts || []);
      setSecurityEvents(se.events || []);
    } catch (err) {
      setApiError(err.message);
    } finally {
      setLoadingResearch(false);
    }
  };

  useEffect(() => {
    loadInitial();
    loadResearch(selectedSymbol);
  }, []);

  const handleSelectSymbol = (sym) => {
    setSelectedSymbol(sym);
    setShowDropdown(false);
    setSearchQuery('');
    loadResearch(sym);
  };

  const handleSearchChange = async (val) => {
    setSearchQuery(val);
    if (!val.trim()) {
      setSearchResults([]);
      setShowDropdown(false);
      return;
    }
    try {
      const res = await api.searchCompanies(val);
      setSearchResults(res.results || []);
      setShowDropdown(true);
    } catch {
      setShowDropdown(false);
    }
  };

  const handleTrade = async (payload) => {
    const res = await api.tradePortfolio(payload);
    setPortfolio(res.portfolio);
    return res;
  };

  const handleUpdateLimits = async (limits) => {
    const pf = await api.updateRiskLimits(limits);
    setPortfolio(pf);
  };

  const handleShockRun = async (payload) => {
    const res = await api.runShockLab(payload);
    setResearch(res.updated_research);
    const [fc, se, ov] = await Promise.all([
      api.forecastHistory(),
      api.securityEvents(),
      api.marketOverview(),
    ]);
    setForecastHistory(fc.forecasts || []);
    setSecurityEvents(se.events || []);
    setOverview(ov);
    return res;
  };

  const handleShockUpload = async (formData) => {
    const res = await api.uploadShockDocument(formData);
    setResearch(res.updated_research);
    const [fc, se, ov] = await Promise.all([
      api.forecastHistory(),
      api.securityEvents(),
      api.marketOverview(),
    ]);
    setForecastHistory(fc.forecasts || []);
    setSecurityEvents(se.events || []);
    setOverview(ov);
    return res;
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-logo">TL</div>
            <div>
              <h1>TrustLens AI</h1>
              <p>Don&apos;t just trust the prediction. See the evidence behind it.</p>
            </div>
          </div>

          <div className="search-box">
            <Search size={16} color="var(--muted)" />
            <input
              className="search-input"
              placeholder="Search NSE company or symbol (e.g. RELIANCE.NS, TCS, HDFCBANK)..."
              value={searchQuery}
              onChange={(e) => handleSearchChange(e.target.value)}
              onFocus={() => searchResults.length && setShowDropdown(true)}
            />
            {showDropdown && searchResults.length > 0 && (
              <div className="search-dropdown">
                {searchResults.map((c) => (
                  <div key={c.symbol} className="search-item" onClick={() => handleSelectSymbol(c.symbol)}>
                    <div>
                      <strong>{c.symbol}</strong> <span className="muted">— {c.name}</span>
                    </div>
                    <span className="badge badge-blue">{c.sector}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span className="badge badge-blue">Active: {selectedSymbol}</span>
            {health && (
              <span className="badge badge-green">
                AI: {health.ai_mode === 'gemini_llm' ? 'Gemini Live' : 'Evidence Synthesis'}
              </span>
            )}
          </div>
        </div>
      </header>

      <nav className="nav-tabs">
        <div className="nav-tabs-inner">
          {TABS.map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                className={`nav-tab ${activeTab === t.id ? 'active' : ''}`}
                onClick={() => setActiveTab(t.id)}
              >
                <Icon size={16} />
                {t.label}
              </button>
            );
          })}
        </div>
      </nav>

      <main className="main-content">
        <div className="disclaimer-bar">
          <span>
            <strong>Paper Trading &amp; Research Disclaimer:</strong> Simulated portfolio only — no real money, no brokerage execution, and no guaranteed returns.
          </span>
          <span className="muted">NSE / BSE Research Desk</span>
        </div>

        {apiError && <div className="danger-banner">{apiError}</div>}

        {activeTab === 'dashboard' && (
          <DashboardPage
            overview={overview}
            portfolio={portfolio}
            selectedSymbol={selectedSymbol}
            onSelectSymbol={handleSelectSymbol}
            onNavigate={setActiveTab}
          />
        )}
        {activeTab === 'research' && (
          <CompanyResearchPage
            research={research}
            loading={loadingResearch}
            onRefresh={() => loadResearch(selectedSymbol, true)}
          />
        )}
        {activeTab === 'debate' && (
          <AiDebatePage research={research} loading={loadingResearch} />
        )}
        {activeTab === 'forecast' && (
          <ForecastPage research={research} forecastHistory={forecastHistory} />
        )}
        {activeTab === 'evidence' && (
          <EvidenceCentrePage research={research} securityEvents={securityEvents} />
        )}
        {activeTab === 'portfolio' && (
          <PaperPortfolioPage
            portfolio={portfolio}
            selectedSymbol={selectedSymbol}
            onTrade={handleTrade}
            onUpdateLimits={handleUpdateLimits}
          />
        )}
        {activeTab === 'shock' && (
          <ShockLabPage
            selectedSymbol={selectedSymbol}
            onRunShock={handleShockRun}
            onUploadShock={handleShockUpload}
          />
        )}
      </main>
    </div>
  );
}
