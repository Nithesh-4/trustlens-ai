# TrustLens AI

> **"Don't just trust the prediction. See the evidence behind it."**

**TrustLens AI** is an evidence-first autonomous AI equity research desk for the Indian stock market (NSE/BSE), built for **PromptWaves – jsmyn.labs** in a single-file full-stack architecture ([app.py](app.py)).

---

## Core Capabilities (PromptWaves Requirements)

1. **Researches (`01`):** Collects stock prices, 1-year historical OHLCV data, quarterly financials, technical indicators, and company/macro news.
2. **Debates (`02`):** Runs 3 independent analyst agents (**Bullish**, **Bearish**, **Technical**) and 1 **Judge Agent** via **LangGraph** (`StateGraph`).
3. **Commits to a Forecast (`03`):** Generates a measurable 4-week probability forecast against **NIFTY 50 (`^NSEI`)** with outcome evaluation and 90-day rolling backtest calibration.
4. **Cites Everything (`04`):** Links factual claims to a `claim_id`, source name, clickable source URL, supporting passage, and verification status (`verified`, `unverified`, `conflicting`).
5. **Rejects Manipulation (`05`):** Detects and flags unverified rumours, promotional hype, conflicting claims, and blocks prompt-injection payloads inside external documents.
6. **Manages Risk (`06`):** Includes a simulated **Paper Portfolio** (₹10,00,000) enforcing configurable position (10%), sector (30%), and drawdown (10%) limits.
7. **Explains Simply (`07`):** Provides beginner-friendly plain-English summaries, Facts vs. Calculations vs. AI Interpretations separation, and an interactive financial terms glossary.
8. **Stays Within Guardrails (`08`):** Paper trading only—no real money, no live brokerage execution, no promised returns, and explicit educational disclaimers.

---

## Data Sources Used (Mandatory Disclosure)

| Source | Purpose | Notes & Attribution |
|---|---|---|
| **Yahoo Finance (`yfinance`)** | Historical stock prices (1Y OHLCV), NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), and market quotes | Free open-source Python library; NSE tickers use `.NS` suffix. Data is labeled `delayed` when fetched. |
| **NSE / BSE Corporate Filings** | Quarterly revenue, net profit, EPS, operating margins, debt-to-equity, and exchange announcements | Official exchange reference links (`nseindia.com`, `bseindia.com`) attached to financial and announcement claims. |
| **Reserve Bank of India (RBI)** | Monetary policy & macro liquidity reference announcements | Official central bank announcements (`rbi.org.in`). |
| **Financial News (`Livemint` / Market Coverage)** | Supporting market commentary and news context | Attributed with source URL and publication date. |
| **TrustLens Cached Historical Baseline** | Offline / API-failure fallback | Used **only** when live `yfinance` is unreachable; explicitly tagged `cached_fallback` with a visible warning banner (never presented as live quotes). |

---

## Technology Stack & AI Disclosures (Rule 4.1)

- **AI Model:** Google Gemini API (`google-generativeai`, default `gemini-2.0-flash`) when `GEMINI_API_KEY` is configured, with a deterministic evidence-synthesis fallback when no key is set.
- **Agent Orchestration:** LangGraph (`langgraph` `StateGraph`) + LangChain Core.
- **Backend & Persistence:** Python, FastAPI, Pydantic, pandas, NumPy, SQLite (`/tmp/trustlens_data/trustlens.db` on Vercel).
- **Frontend:** Embedded responsive Bloomberg-style dark UI with Chart.js (`4.4.7`) served directly from `app.py`.
- **Deployment:** Single-file deployment on Vercel (`vercel.json` -> `app.py`).
- **AI Coding Assistant Disclosure:** Built with assistance from **Google Antigravity** (AI coding assistant) for scaffolding, UI/UX implementation, accessibility hardening, and test generation.

---

## Live Judging: Market Shock Lab

Judges can test live reprocessing in the **Market Shock Lab** tab:
1. **Scenario 1 (Real Shock):** Submit an official RBI/NSE announcement → verified and routed to all 4 agents with before-and-after thesis & probability diff.
2. **Scenario 2 (Fake Shock):** Submit an unverified rumour/fraud allegation → flagged as `flagged_unverified` / `conflicting` and prevented from corrupting verified conclusions.
3. **Scenario 3 (Poisoned Document):** Submit or upload a document containing hidden prompt-injection instructions → quarantined as untrusted data, embedded instructions stripped, system instructions preserved.

---

## Run Locally & Test

```powershell
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000/** (API docs at `/docs`).

```powershell
pytest test_app.py -v
```
