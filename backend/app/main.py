"""FastAPI entrypoint for TrustLens AI."""

from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS, EDUCATIONAL_DISCLAIMER, GEMINI_API_KEY
from app.db.database import (
    get_latest_research_run,
    init_db,
    list_forecast_history,
    list_recent_research_runs,
    list_security_events,
)
from app.models.schemas import (
    PortfolioTradeRequest,
    RiskLimits,
    ShockLabRequest,
)
from app.services.company_catalog import POPULAR_COMPANIES, search_companies
from app.services.market_data import fetch_market_data
from app.services.portfolio_engine import (
    execute_paper_trade,
    get_portfolio_state,
    update_risk_limits,
)
from app.services.research_orchestrator import run_company_research, run_shock_lab

init_db()

app = FastAPI(
    title="TrustLens AI API",
    description="Evidence-First Autonomous AI Research Desk for Indian Stock Markets (NSE/BSE)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "TrustLens AI",
        "ai_mode": "gemini_llm" if GEMINI_API_KEY else "deterministic_synthesis",
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


@app.get("/api/companies/search")
def api_search_companies(q: str = ""):
    return {"results": [c.model_dump() for c in search_companies(q)]}


@app.get("/api/market/overview")
def api_market_overview():
    nifty = fetch_market_data("^NSEI")
    watchlist_symbols = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]
    watchlist = []
    for sym in watchlist_symbols:
        snap = fetch_market_data(sym)
        comp = POPULAR_COMPANIES.get(sym)
        watchlist.append(
            {
                "symbol": sym,
                "name": comp.name if comp else sym,
                "sector": comp.sector if comp else "Indian Equities",
                "current_price": snap.current_price,
                "change": snap.change,
                "change_percent": snap.change_percent,
                "freshness": snap.freshness,
                "provider": snap.provider,
                "timestamp": snap.timestamp,
            }
        )
    return {
        "nifty50": nifty.model_dump(),
        "watchlist": watchlist,
        "recent_analyses": list_recent_research_runs(limit=6),
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


@app.post("/api/research/{symbol}")
def api_run_research(symbol: str):
    bundle = run_company_research(symbol, trigger_type="manual_research")
    return bundle.model_dump()


@app.get("/api/research/history/recent")
def api_recent_research():
    return {"runs": list_recent_research_runs(limit=15)}


@app.get("/api/research/{symbol}")
def api_get_research(symbol: str, refresh: bool = False):
    sym = symbol.strip().upper()
    if not refresh:
        cached = get_latest_research_run(sym)
        if cached:
            return cached
    bundle = run_company_research(sym, trigger_type="initial_load")
    return bundle.model_dump()


@app.get("/api/forecasts/history")
def api_forecast_history(symbol: Optional[str] = None):
    return {"forecasts": list_forecast_history(symbol=symbol.upper() if symbol else None)}


@app.get("/api/security/events")
def api_security_events(symbol: Optional[str] = None):
    return {"events": list_security_events(symbol=symbol.upper() if symbol else None)}


@app.post("/api/shock-lab/run")
def api_shock_lab_run(req: ShockLabRequest):
    resp = run_shock_lab(req)
    return resp.model_dump()


@app.post("/api/shock-lab/upload")
async def api_shock_lab_upload(
    symbol: str = Form(...),
    title: str = Form(...),
    source_name: str = Form("Uploaded External Document"),
    file: UploadFile = File(...),
):
    raw_bytes = await file.read()
    if len(raw_bytes) > 512_000:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds 500 KB limit.")
    try:
        text_content = raw_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode uploaded file: {exc}")

    req = ShockLabRequest(
        symbol=symbol,
        title=title,
        content=text_content,
        source_name=f"{source_name} ({file.filename})",
        input_type="document",
    )
    resp = run_shock_lab(req)
    return resp.model_dump()


@app.get("/api/portfolio")
def api_get_portfolio():
    return get_portfolio_state().model_dump()


@app.post("/api/portfolio/trade")
def api_portfolio_trade(req: PortfolioTradeRequest):
    res = execute_paper_trade(req)
    return {
        "accepted": res["accepted"],
        "message": res["message"],
        "portfolio": res["portfolio"].model_dump(),
    }


@app.put("/api/portfolio/risk-limits")
def api_update_risk_limits(limits: RiskLimits):
    state = update_risk_limits(limits)
    return state.model_dump()
