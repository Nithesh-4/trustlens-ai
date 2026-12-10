# TrustLens AI

> **"Don't just trust the prediction. See the evidence behind it."**

**TrustLens AI** is an evidence-first autonomous AI equity research desk for the Indian stock market (NSE/BSE), built for **PromptWaves – jsmyn.labs** in a single-file full-stack architecture ([app.py](app.py)).

- **Live Deployed App:** https://trustlens-ai-8dsz.vercel.app/
- **GitHub Repository:** https://github.com/Nithesh-4/trustlens-ai

---

## Hackathon Requirements Checklist (PromptWaves)

| # | Requirement | Implementation in TrustLens AI |
|---|---|---|
| **01** | **Researches** | Collects 1-year OHLCV market prices, NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), quarterly financials, technical indicators (`RSI-14`, `MACD`, `SMA-20/50`, `EMA-12/26`), and company/macro news. |
| **02** | **Debates** | Runs 3 independent analyst agents (**Bullish**, **Bearish**, **Technical**) and 1 **Judge Agent** via **LangGraph** (`StateGraph`), highlighting disagreements, evidence citations, and uncertainty. |
| **03** | **Commits to a Forecast** | Estimates a measurable 4-week probability of outperforming **NIFTY 50 (`^NSEI`)** with direction, supporting/opposing drivers, 90-day rolling backtesting, and outcome evaluation (`POST /api/forecasts/{id}/evaluate`). |
| **04** | **Cites Everything** | Links factual claims to a unique `claim_id`, source name, clickable source URL, supporting passage, publication date, reporting period, verification status (`verified`, `unverified`, `conflicting`), and verification explanation. |
| **05** | **Rejects Manipulation** | Detects unverified rumours, promotional hype, conflicting claims, and blocks prompt-injection payloads embedded inside external documents. |
| **06** | **Manages Risk** | Simulated **Paper Portfolio** (₹10,00,000 initial virtual capital) enforcing configurable **10% max company allocation**, **30% max sector allocation**, and **10% max drawdown** limits. |
| **07** | **Explains Simply** | Plain-English beginner summaries, Facts vs. Calculations vs. AI Interpretations separation, and an interactive financial terms glossary (`RSI`, `MACD`, `20-DMA`, `D/E`, `Drawdown`). |
| **08** | **Stays Within Guardrails** | Paper trading only—no real money, no live brokerage connections, no promised returns, and explicit educational disclaimers (including on the Sign In / Sign Up screen). |

---

## Data Sources Used (Mandatory Disclosure)

| Source | Purpose | Attribution & Terms Compliance |
|---|---|---|
| **Yahoo Finance (`yfinance`)** | 1-year historical stock prices (OHLCV), NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), market quotes, and company news | Free open-source Python library; NSE tickers use `.NS` suffix. Data is labeled `delayed` when fetched. |
| **NSE / BSE Corporate Filings** | Quarterly revenue, net profit, EPS, operating margins, debt-to-equity, and exchange announcements | Official exchange reference links (`nseindia.com`, `bseindia.com`) attached to financial and announcement claims. |
| **Reserve Bank of India (RBI)** | Monetary policy & macro liquidity reference announcements | Official central bank announcements (`rbi.org.in`). |
| **TrustLens Cached Historical Baseline** | Offline / API-failure fallback | Used **only** when live `yfinance` is unreachable; explicitly labeled `cached_fallback` with a visible freshness warning banner (never presented as live quotes). |

---

## Technology Stack, Security & AI Disclosures (Rule 4.1)

- **AI Model:** Google Gemini API (`google-generativeai`, default `gemini-2.0-flash`) when `GEMINI_API_KEY` is configured, with a deterministic evidence-synthesis fallback when no key is set.
- **Agent Orchestration:** LangGraph (`langgraph` `StateGraph`) + LangChain Core.
- **Backend & Analytics:** Python, FastAPI, Pydantic, pandas, NumPy, SQLite (`/tmp/trustlens_data/trustlens.db` on Vercel).
- **Frontend:** Responsive dark-navy Bloomberg-style 7-page dashboard with Chart.js (`4.4.7`) served directly from `app.py`.
- **Authentication & Security:** Sign Up / Sign In with **PBKDF2-HMAC-SHA256** password hashing (120,000 iterations + random salt), signed **HMAC-SHA256** Bearer tokens, isolated per-user Paper Portfolios, strict symbol validation, HTML XSS escaping, and HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- **Deployment:** Single-file deployment on Vercel (`vercel.json` -> `app.py`).
- **AI Coding Assistant Disclosure:** Built with assistance from **Google Antigravity** (AI coding assistant) for full-stack architecture, UI/UX implementation, accessibility hardening, security review, and automated testing.

---

## Live Judging: Market Shock Lab (3 Required Scenarios)

Judges can test live reprocessing in the **Market Shock Lab** tab:
1. **Scenario 1 — Real Shock:** Submit an official RBI/NSE announcement → verified against trusted sources and routed to all 4 agents, displaying before-and-after thesis & forecast changes.
2. **Scenario 2 — Fake Shock:** Submit an unverified rumour/fraud allegation → flagged as `flagged_unverified` / `conflicting` and prevented from corrupting verified conclusions.
3. **Scenario 3 — Poisoned Document:** Submit or upload a `.txt`/`.md`/`.json` document containing hidden prompt-injection instructions → treated as untrusted data, embedded instructions stripped, system instructions preserved, and security warnings logged.

---

## Run Locally & Test

```powershell
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000/** (Swagger API docs at `/docs`).

```powershell
pytest test_app.py -v
```

---

## Disclaimer

★ *This platform is intended for informational and educational purposes only, not financial or investment advice. Users should independently verify sources and exercise their own judgment before making decisions. No real-money trading or brokerage execution is supported.*
