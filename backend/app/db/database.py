"""SQLite persistence layer for TrustLens AI (covers all 12 PRD entities)."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.config import DB_PATH


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Initialize all 12 logical tables if they do not exist."""
    with get_conn() as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS companies (
                symbol TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                exchange TEXT NOT NULL,
                sector TEXT NOT NULL,
                industry TEXT,
                description TEXT,
                beginner_summary TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS market_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                provider TEXT NOT NULL,
                freshness TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS financial_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                provider TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_items (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                title TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                published_at TEXT NOT NULL,
                category TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS research_reports (
                run_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                overall_stance TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                probability_outperform_pct REAL NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS security_events (
                event_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                security_result TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolios (
                portfolio_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                initial_capital_inr REAL NOT NULL,
                cash_inr REAL NOT NULL,
                peak_value_inr REAL NOT NULL,
                risk_limits_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolio_holdings (
                portfolio_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                sector TEXT NOT NULL,
                shares REAL NOT NULL,
                avg_price REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (portfolio_id, symbol)
            );

            CREATE TABLE IF NOT EXISTS portfolio_transactions (
                tx_id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                amount_inr REAL NOT NULL,
                price REAL NOT NULL,
                shares REAL NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_history (
                run_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                trigger_type TEXT NOT NULL,
                bundle_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed default paper portfolio if missing
        cur.execute(
            "SELECT portfolio_id FROM portfolios WHERE portfolio_id = ?",
            ("default-paper-portfolio",),
        )
        if not cur.fetchone():
            default_limits = {
                "max_company_allocation_pct": 10.0,
                "max_sector_allocation_pct": 30.0,
                "max_drawdown_pct": 10.0,
            }
            cur.execute(
                """
                INSERT INTO portfolios (
                    portfolio_id, name, initial_capital_inr, cash_inr,
                    peak_value_inr, risk_limits_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "default-paper-portfolio",
                    "TrustLens Simulated Paper Portfolio",
                    1000000.0,
                    1000000.0,
                    1000000.0,
                    json.dumps(default_limits),
                    _now_iso(),
                ),
            )


def save_research_run(
    run_id: str,
    symbol: str,
    trigger_type: str,
    bundle_dict: Dict[str, Any],
) -> None:
    now = _now_iso()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO analysis_history (run_id, symbol, trigger_type, bundle_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, symbol, trigger_type, json.dumps(bundle_dict), now),
        )
        judge = bundle_dict.get("judge", {})
        cur.execute(
            """
            INSERT OR REPLACE INTO research_reports (run_id, symbol, overall_stance, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, symbol, judge.get("overall_stance", "Neutral / Mixed"), json.dumps(judge), now),
        )
        forecast = bundle_dict.get("forecast", {})
        if forecast:
            cur.execute(
                """
                INSERT OR REPLACE INTO forecasts (
                    forecast_id, run_id, symbol, direction, probability_outperform_pct, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    forecast["forecast_id"],
                    run_id,
                    symbol,
                    forecast["direction"],
                    forecast["probability_outperform_pct"],
                    json.dumps(forecast),
                    now,
                ),
            )
        for ev in bundle_dict.get("evidence", []):
            cur.execute(
                """
                INSERT INTO evidence (run_id, symbol, claim_id, verification_status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, symbol, ev["claim_id"], ev["verification_status"], json.dumps(ev), now),
            )
        for ag in bundle_dict.get("agents", []):
            cur.execute(
                """
                INSERT INTO agent_analyses (run_id, symbol, agent_name, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, symbol, ag["agent_name"], json.dumps(ag), now),
            )


def get_latest_research_run(symbol: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT bundle_json FROM analysis_history
            WHERE symbol = ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (symbol,),
        )
        row = cur.fetchone()
        return json.loads(row["bundle_json"]) if row else None


def list_recent_research_runs(limit: int = 10) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT run_id, symbol, trigger_type, bundle_json, created_at
            FROM analysis_history
            ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        )
        rows = cur.fetchall()
        results = []
        for r in rows:
            bundle = json.loads(r["bundle_json"])
            results.append(
                {
                    "run_id": r["run_id"],
                    "symbol": r["symbol"],
                    "company_name": bundle.get("company", {}).get("name", r["symbol"]),
                    "trigger_type": r["trigger_type"],
                    "overall_stance": bundle.get("judge", {}).get("overall_stance", "Neutral / Mixed"),
                    "probability_outperform_pct": bundle.get("forecast", {}).get(
                        "probability_outperform_pct", 50.0
                    ),
                    "created_at": r["created_at"],
                }
            )
        return results


def save_security_event(event_dict: Dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO security_events (event_id, symbol, security_result, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event_dict["event_id"],
                event_dict["symbol"],
                event_dict["security_result"],
                json.dumps(event_dict),
                event_dict["timestamp"],
            ),
        )


def list_security_events(symbol: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.cursor()
        if symbol:
            cur.execute(
                """
                SELECT payload_json FROM security_events
                WHERE symbol = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (symbol, limit),
            )
        else:
            cur.execute(
                """
                SELECT payload_json FROM security_events
                ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            )
        return [json.loads(r["payload_json"]) for r in cur.fetchall()]


def list_forecast_history(symbol: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.cursor()
        if symbol:
            cur.execute(
                """
                SELECT payload_json FROM forecasts
                WHERE symbol = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (symbol, limit),
            )
        else:
            cur.execute(
                """
                SELECT payload_json FROM forecasts
                ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            )
        return [json.loads(r["payload_json"]) for r in cur.fetchall()]
