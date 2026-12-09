"""Simulated Paper Portfolio & Deterministic Risk Management Engine (FR-07)."""

import json
import uuid
from datetime import datetime, timezone
from typing import Dict, List

from app.config import EDUCATIONAL_DISCLAIMER
from app.db.database import get_conn
from app.models.schemas import (
    PortfolioHolding,
    PortfolioState,
    PortfolioTradeRequest,
    PortfolioTransaction,
    RiskLimits,
)
from app.services.market_data import fetch_market_data, get_company_info


PORTFOLIO_ID = "default-paper-portfolio"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_portfolio_state() -> PortfolioState:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM portfolios WHERE portfolio_id = ?", (PORTFOLIO_ID,))
        p_row = cur.fetchone()
        limits = RiskLimits(**json.loads(p_row["risk_limits_json"]))
        cash_inr = float(p_row["cash_inr"])
        initial_cap = float(p_row["initial_capital_inr"])
        peak_val = float(p_row["peak_value_inr"])

        cur.execute("SELECT * FROM portfolio_holdings WHERE portfolio_id = ?", (PORTFOLIO_ID,))
        h_rows = cur.fetchall()

        cur.execute(
            """
            SELECT * FROM portfolio_transactions
            WHERE portfolio_id = ?
            ORDER BY timestamp DESC LIMIT 30
            """,
            (PORTFOLIO_ID,),
        )
        t_rows = cur.fetchall()

    holdings_raw = []
    invested_value = 0.0
    for r in h_rows:
        sym = r["symbol"]
        shares = float(r["shares"])
        avg_price = float(r["avg_price"])
        mkt = fetch_market_data(sym)
        cur_price = mkt.current_price
        mkt_val = round(shares * cur_price, 2)
        invested_value += mkt_val
        pnl = round((cur_price - avg_price) * shares, 2)
        pnl_pct = round(((cur_price - avg_price) / avg_price) * 100.0, 2) if avg_price > 0 else 0.0
        holdings_raw.append(
            {
                "symbol": sym,
                "company_name": r["company_name"],
                "sector": r["sector"],
                "shares": round(shares, 4),
                "avg_price": round(avg_price, 2),
                "current_price": round(cur_price, 2),
                "market_value": mkt_val,
                "pnl_inr": pnl,
                "pnl_pct": pnl_pct,
            }
        )

    total_value = round(cash_inr + invested_value, 2)
    if total_value > peak_val:
        peak_val = total_value
        with get_conn() as conn:
            conn.execute(
                "UPDATE portfolios SET peak_value_inr = ? WHERE portfolio_id = ?",
                (peak_val, PORTFOLIO_ID),
            )

    drawdown_pct = round(((peak_val - total_value) / peak_val) * 100.0, 2) if peak_val > 0 else 0.0
    total_pnl = round(total_value - initial_cap, 2)
    total_pnl_pct = round((total_pnl / initial_cap) * 100.0, 2) if initial_cap > 0 else 0.0

    holdings: List[PortfolioHolding] = []
    sector_exposure: Dict[str, float] = {}
    risk_alerts: List[str] = []

    for h in holdings_raw:
        alloc_pct = round((h["market_value"] / total_value) * 100.0, 2) if total_value > 0 else 0.0
        holdings.append(PortfolioHolding(**h, allocation_pct=alloc_pct))
        sector_exposure[h["sector"]] = round(sector_exposure.get(h["sector"], 0.0) + alloc_pct, 2)
        if alloc_pct > limits.max_company_allocation_pct:
            risk_alerts.append(
                f"Company limit breach: {h['symbol']} is {alloc_pct:.1f}% (limit {limits.max_company_allocation_pct:.1f}%)."
            )

    for sec, pct in sector_exposure.items():
        if pct > limits.max_sector_allocation_pct:
            risk_alerts.append(
                f"Sector limit breach: {sec} exposure is {pct:.1f}% (limit {limits.max_sector_allocation_pct:.1f}%)."
            )

    if drawdown_pct > limits.max_drawdown_pct:
        risk_alerts.append(
            f"Drawdown alert: Portfolio drawdown {drawdown_pct:.1f}% exceeds {limits.max_drawdown_pct:.1f}% limit."
        )

    transactions = [
        PortfolioTransaction(
            tx_id=t["tx_id"],
            timestamp=t["timestamp"],
            symbol=t["symbol"],
            action=t["action"],
            amount_inr=float(t["amount_inr"]),
            price=float(t["price"]),
            shares=float(t["shares"]),
            status=t["status"],
            reason=t["reason"],
        )
        for t in t_rows
    ]

    return PortfolioState(
        portfolio_id=PORTFOLIO_ID,
        name=p_row["name"],
        initial_capital_inr=initial_cap,
        cash_inr=round(cash_inr, 2),
        invested_value_inr=round(invested_value, 2),
        total_value_inr=total_value,
        total_pnl_inr=total_pnl,
        total_pnl_pct=total_pnl_pct,
        current_drawdown_pct=drawdown_pct,
        risk_limits=limits,
        risk_alerts=risk_alerts,
        sector_exposure=sector_exposure,
        holdings=holdings,
        transactions=transactions,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


def update_risk_limits(limits: RiskLimits) -> PortfolioState:
    with get_conn() as conn:
        conn.execute(
            "UPDATE portfolios SET risk_limits_json = ?, updated_at = ? WHERE portfolio_id = ?",
            (limits.model_dump_json(), _now_iso(), PORTFOLIO_ID),
        )
    return get_portfolio_state()


def execute_paper_trade(req: PortfolioTradeRequest) -> Dict[str, object]:
    """Execute or deterministically block a simulated trade if it violates configured risk limits."""
    sym = req.symbol.strip().upper()
    state = get_portfolio_state()
    mkt = fetch_market_data(sym)
    company = get_company_info(sym)
    price = mkt.current_price
    amount = round(req.allocation_amount_inr, 2)
    shares = round(amount / price, 4) if price > 0 else 0.0
    now = _now_iso()
    tx_id = f"TX-{uuid.uuid4().hex[:8].upper()}"

    if req.action == "BUY":
        if amount > state.cash_inr:
            reason = f"Insufficient simulated cash (₹{state.cash_inr:,.2f} available, requested ₹{amount:,.2f})."
            _record_tx(tx_id, sym, "BLOCKED", amount, price, shares, "blocked_risk_limit", reason, now)
            return {"accepted": False, "message": reason, "portfolio": get_portfolio_state()}

        if state.current_drawdown_pct >= state.risk_limits.max_drawdown_pct:
            reason = (
                f"Blocked by max drawdown control: current drawdown {state.current_drawdown_pct:.1f}% "
                f">= limit {state.risk_limits.max_drawdown_pct:.1f}%."
            )
            _record_tx(tx_id, sym, "BLOCKED", amount, price, shares, "blocked_risk_limit", reason, now)
            return {"accepted": False, "message": reason, "portfolio": get_portfolio_state()}

        existing = next((h for h in state.holdings if h.symbol == sym), None)
        existing_val = existing.market_value if existing else 0.0
        new_company_pct = ((existing_val + amount) / state.total_value_inr) * 100.0
        if new_company_pct > state.risk_limits.max_company_allocation_pct:
            reason = (
                f"Blocked by company position limit: {sym} allocation would become {new_company_pct:.1f}%, "
                f"exceeding max {state.risk_limits.max_company_allocation_pct:.1f}%."
            )
            _record_tx(tx_id, sym, "BLOCKED", amount, price, shares, "blocked_risk_limit", reason, now)
            return {"accepted": False, "message": reason, "portfolio": get_portfolio_state()}

        existing_sector_pct = state.sector_exposure.get(company.sector, 0.0)
        added_pct = (amount / state.total_value_inr) * 100.0
        new_sector_pct = existing_sector_pct + added_pct
        if new_sector_pct > state.risk_limits.max_sector_allocation_pct:
            reason = (
                f"Blocked by sector exposure limit: {company.sector} would become {new_sector_pct:.1f}%, "
                f"exceeding max {state.risk_limits.max_sector_allocation_pct:.1f}%."
            )
            _record_tx(tx_id, sym, "BLOCKED", amount, price, shares, "blocked_risk_limit", reason, now)
            return {"accepted": False, "message": reason, "portfolio": get_portfolio_state()}

        # Execute simulated BUY
        with get_conn() as conn:
            new_cash = state.cash_inr - amount
            conn.execute(
                "UPDATE portfolios SET cash_inr = ?, updated_at = ? WHERE portfolio_id = ?",
                (new_cash, now, PORTFOLIO_ID),
            )
            if existing:
                total_shares = existing.shares + shares
                new_avg = ((existing.shares * existing.avg_price) + amount) / total_shares
                conn.execute(
                    """
                    UPDATE portfolio_holdings
                    SET shares = ?, avg_price = ?, updated_at = ?
                    WHERE portfolio_id = ? AND symbol = ?
                    """,
                    (total_shares, new_avg, now, PORTFOLIO_ID, sym),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO portfolio_holdings (portfolio_id, symbol, company_name, sector, shares, avg_price, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (PORTFOLIO_ID, sym, company.name, company.sector, shares, price, now),
                )

        reason = req.note or f"Simulated BUY {shares} shares of {sym} at ₹{price:,.2f}."
        _record_tx(tx_id, sym, "BUY", amount, price, shares, "executed", reason, now)
        return {"accepted": True, "message": reason, "portfolio": get_portfolio_state()}

    # SELL
    existing = next((h for h in state.holdings if h.symbol == sym), None)
    if not existing:
        reason = f"No simulated holding found for {sym} to sell."
        _record_tx(tx_id, sym, "BLOCKED", amount, price, shares, "blocked_risk_limit", reason, now)
        return {"accepted": False, "message": reason, "portfolio": get_portfolio_state()}

    sell_value = min(amount, existing.market_value)
    sell_shares = round(sell_value / price, 4) if price > 0 else existing.shares
    remaining_shares = round(existing.shares - sell_shares, 4)

    with get_conn() as conn:
        conn.execute(
            "UPDATE portfolios SET cash_inr = ?, updated_at = ? WHERE portfolio_id = ?",
            (state.cash_inr + sell_value, now, PORTFOLIO_ID),
        )
        if remaining_shares <= 0.001:
            conn.execute(
                "DELETE FROM portfolio_holdings WHERE portfolio_id = ? AND symbol = ?",
                (PORTFOLIO_ID, sym),
            )
        else:
            conn.execute(
                "UPDATE portfolio_holdings SET shares = ?, updated_at = ? WHERE portfolio_id = ? AND symbol = ?",
                (remaining_shares, now, PORTFOLIO_ID, sym),
            )

    reason = req.note or f"Simulated SELL {sell_shares} shares of {sym} at ₹{price:,.2f}."
    _record_tx(tx_id, sym, "SELL", sell_value, price, sell_shares, "executed", reason, now)
    return {"accepted": True, "message": reason, "portfolio": get_portfolio_state()}


def _record_tx(
    tx_id: str,
    symbol: str,
    action: str,
    amount: float,
    price: float,
    shares: float,
    status: str,
    reason: str,
    timestamp: str,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO portfolio_transactions (
                tx_id, portfolio_id, symbol, action, amount_inr, price, shares, status, reason, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (tx_id, PORTFOLIO_ID, symbol, action, amount, price, shares, status, reason, timestamp),
        )
