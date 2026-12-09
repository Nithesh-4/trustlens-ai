# TrustLens AI

> **"Don't just trust the prediction. See the evidence behind it."**

**TrustLens AI** is an evidence-first, autonomous AI equity research desk for Indian stock markets (NSE/BSE), built for **PromptWaves – jsmyn.labs**.

---

## Core Capabilities

- **Company Search & Market Data (`FR-01`, `FR-02`, `FR-09`)**: Search popular NSE stocks (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`, etc.) with `yfinance` market data, NIFTY 50 (`^NSEI`) benchmark tracking, explicit provider/timestamp/freshness badges, and automatic labeled cached historical fallback when offline.
- **LangGraph Multi-Agent Research Desk (`FR-03`)**:
  - **Bullish Analyst**: Positive financial indicators, revenue/profit growth, ROE, and verified catalysts.
  - **Bearish Analyst**: Valuation multiples, leverage, margin pressures, and macro risks.
  - **Technical Analyst**: Deterministic RSI(14), MACD(12,26,9), SMA(20/50), EMA(12/26), volume ratio, and 20-day support/resistance.
  - **Judge Agent**: Weighs evidence quality, rejects unsupported/unverified claims, separates **Facts vs. Calculations vs. AI Interpretations**, and writes a beginner-friendly thesis.
- **Evidence & Citation Verification Engine (`FR-04`)**: Every important factual claim is linked to a `claim_id`, source name, source URL, supporting passage, publication date, reporting period, and verification status (`verified`, `unverified`, `conflicting`).
- **Probability-Based Forecast Engine (`FR-05`)**: Estimates the 4-week probability of outperforming the NIFTY 50 (`^NSEI`) with explicit start/end dates, benchmark comparison, uncertainty disclosure, and stored forecast history.
- **Manipulation Detection & Shock Lab (`FR-06`, `FR-10`, Section 6)**:
  - **Scenario 1 (Real Market Shock)**: Verifies official RBI/NSE/BSE sources and updates thesis & forecast with a before/after diff.
  - **Scenario 2 (Fake Market Shock)**: Flags unverified rumours and prevents them from corrupting verified conclusions.
  - **Scenario 3 (Poisoned Document)**: Isolates untrusted external text, detects and strips prompt-injection payloads, preserves system instructions, and logs a security event.
- **Simulated Paper Portfolio & Risk Management (`FR-07`)**: ₹10,00,000 simulated portfolio with deterministic risk guardrails (default: 10% max company allocation, 30% max sector allocation, 10% max drawdown). **No real money or brokerage execution.**

---

## Project Structure

```text
backend/
  app/
    config.py                 # Environment & disclaimer configuration
    main.py                   # FastAPI REST endpoints
    db/database.py            # SQLite persistence (12 PRD entities)
    models/schemas.py         # Pydantic data models
    services/
      company_catalog.py      # NSE company catalog & baseline records
      market_data.py          # yfinance + labeled cached fallback
      technicals.py           # Deterministic RSI, MACD, SMA, EMA, S/R
      evidence_engine.py      # Citation & claim verification engine
      security_engine.py      # Prompt-injection & rumour detection
      agents.py               # LangGraph 4-agent research workflow
      forecast_engine.py      # 4-week NIFTY 50 outperformance forecast
      portfolio_engine.py     # Paper portfolio & risk-limit guardrails
      research_orchestrator.py# End-to-end research & Shock Lab diffing
  tests/
    test_trustlens.py         # Automated acceptance tests
frontend/
  src/
    App.jsx                   # 7-page dashboard shell & navigation
    api.js                    # Backend REST client
    pages/
      DashboardPage.jsx       # Market overview, watchlist, recent runs
      CompanyResearchPage.jsx # Price & financial Chart.js charts + news
      AiDebatePage.jsx        # 3 Analysts + Judge + Facts vs AI
      ForecastPage.jsx        # 4W NIFTY 50 outperformance + history
      EvidenceCentrePage.jsx  # Filterable citations & security audit log
      PaperPortfolioPage.jsx  # Simulated trades, sector chart, risk limits
      ShockLabPage.jsx        # 3 presets, file upload, before/after diff
```

---

## Quick Start

### 1. Backend (FastAPI + LangGraph)

```powershell
cd backend
copy .env.example .env
# Optional: Add GEMINI_API_KEY in backend/.env for live Gemini LLM synthesis.
# Without a key, TrustLens AI runs in deterministic evidence-synthesis mode.

.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite + Chart.js)

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

### 3. Run Acceptance Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

---

## AI & Data Disclosures

- **AI Models & Frameworks**: Google Gemini API (`google-generativeai`), LangGraph (`langgraph`), FastAPI, React, Vite, Chart.js.
- **Market Data**: `yfinance` (delayed/historical quotes) and curated NSE/BSE/RBI reference records. When live feeds are unreachable, TrustLens AI explicitly labels data as `cached_fallback` and never fabricates live quotes.
- **Educational Disclaimer**: This platform is for educational and hackathon demonstration purposes only. It does not execute real trades or provide financial advice.
