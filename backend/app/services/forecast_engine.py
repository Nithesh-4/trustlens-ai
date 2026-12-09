"""Probability-Based Forecast Engine (FR-05) comparing stock vs NIFTY 50 over 4 weeks."""

import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from app.models.schemas import (
    AgentFinding,
    CompanyInfo,
    FinancialReportData,
    ForecastRecord,
    JudgeThesis,
    MarketDataSnapshot,
    SecurityEvent,
    TechnicalIndicators,
)


def _recent_4w_return_pct(snapshot: Optional[MarketDataSnapshot]) -> float:
    if not snapshot or len(snapshot.history) < 20:
        return 0.0
    latest = snapshot.history[-1].close
    past = snapshot.history[-20].close
    if past <= 0:
        return 0.0
    return round(((latest - past) / past) * 100.0, 2)


def _compute_historical_backtest(
    market_data: MarketDataSnapshot, nifty_data: Optional[MarketDataSnapshot]
) -> tuple[Optional[float], int]:
    """Check how often trailing 20-day momentum matched the next 20-day outperformance vs NIFTY 50."""
    if not nifty_data or len(market_data.history) < 60 or len(nifty_data.history) < 60:
        return None, 0
    s_closes = [p.close for p in market_data.history]
    n_closes = [p.close for p in nifty_data.history]
    n_len = min(len(s_closes), len(n_closes))
    s_closes = s_closes[-n_len:]
    n_closes = n_closes[-n_len:]

    hits = 0
    total = 0
    for idx in range(20, n_len - 20):
        s_prev_ret = (s_closes[idx] - s_closes[idx - 20]) / s_closes[idx - 20]
        n_prev_ret = (n_closes[idx] - n_closes[idx - 20]) / n_closes[idx - 20]
        pred_outperform = s_prev_ret >= n_prev_ret

        s_next_ret = (s_closes[idx + 20] - s_closes[idx]) / s_closes[idx]
        n_next_ret = (n_closes[idx + 20] - n_closes[idx]) / n_closes[idx]
        actual_outperform = s_next_ret >= n_next_ret

        if pred_outperform == actual_outperform:
            hits += 1
        total += 1

    if total == 0:
        return None, 0
    return round((hits / total) * 100.0, 1), total


def generate_forecast(
    symbol: str,
    company: CompanyInfo,
    market_data: MarketDataSnapshot,
    nifty_data: Optional[MarketDataSnapshot],
    financials: FinancialReportData,
    technicals: TechnicalIndicators,
    agents: List[AgentFinding],
    judge: JudgeThesis,
    security_events: Optional[List[SecurityEvent]] = None,
) -> ForecastRecord:
    now = datetime.now(timezone.utc)
    start_date = now.date().isoformat()
    end_date = (now.date() + timedelta(days=28)).isoformat()

    stock_4w = _recent_4w_return_pct(market_data)
    nifty_4w = _recent_4w_return_pct(nifty_data)
    rel_momentum = stock_4w - nifty_4w

    # Deterministic base score centered at 50%
    prob = 50.0
    positives: List[str] = []
    negatives: List[str] = []

    if technicals.trend == "Bullish":
        prob += 7.0
        positives.append(f"Bullish technical trend (MACD={technicals.macd}, RSI={technicals.rsi_14}).")
    elif technicals.trend == "Bearish":
        prob -= 7.0
        negatives.append(f"Bearish technical trend (MACD={technicals.macd}, RSI={technicals.rsi_14}).")

    if rel_momentum > 2.0:
        prob += 4.5
        positives.append(f"Recent 4-week relative outperformance vs NIFTY 50 ({rel_momentum:+.2f}%).")
    elif rel_momentum < -2.0:
        prob -= 4.5
        negatives.append(f"Recent 4-week underperformance vs NIFTY 50 ({rel_momentum:+.2f}%).")

    if financials.periods and len(financials.periods) >= 2:
        latest = financials.periods[0]
        prev = financials.periods[1]
        if prev.net_profit_cr > 0 and latest.net_profit_cr > prev.net_profit_cr:
            prob += 4.0
            positives.append(f"Sequential net profit growth in {latest.period} (₹{latest.net_profit_cr:,.0f} Cr).")
        elif latest.net_profit_cr < prev.net_profit_cr:
            prob -= 3.5
            negatives.append(f"Sequential net profit softness in {latest.period}.")

    if judge.overall_stance == "Constructive":
        prob += 4.0
    elif judge.overall_stance == "Cautious":
        prob -= 4.0

    # Verified shock adjustments ONLY (unverified/injected events do NOT move forecast!)
    for sev in security_events or []:
        if sev.security_result == "safe_verified":
            text_l = f"{sev.title} {sev.sanitized_extract}".lower()
            if any(k in text_l for k in ("cut", "easing", "contract win", "order win", "dividend", "surge", "beat")):
                prob += 5.0
                positives.append(f"Verified positive catalyst: {sev.title}")
            elif any(k in text_l for k in ("hike", "tightening", "penalty", "slowdown", "miss", "downgrade")):
                prob -= 5.0
                negatives.append(f"Verified negative catalyst: {sev.title}")

    prob = round(min(82.0, max(18.0, prob)), 1)

    if prob >= 55.0:
        direction = "Outperform NIFTY 50"
    elif prob <= 45.0:
        direction = "Underperform NIFTY 50"
    else:
        direction = "In-line with NIFTY 50"

    if not positives:
        positives.append("Established large-cap institutional liquidity and verified exchange reporting.")
    if not negatives:
        negatives.append("Broad market volatility and RBI/global macro sensitivity.")

    bt_acc, bt_windows = _compute_historical_backtest(market_data, nifty_data)

    return ForecastRecord(
        forecast_id=f"FC-{uuid.uuid4().hex[:8].upper()}",
        symbol=symbol,
        company_name=company.name,
        direction=direction,
        probability_outperform_pct=prob,
        timeframe="Next 4 Weeks (28 days)",
        start_date=start_date,
        end_date=end_date,
        benchmark_symbol="^NSEI",
        benchmark_name="NIFTY 50",
        stock_recent_4w_return_pct=stock_4w,
        nifty_recent_4w_return_pct=nifty_4w,
        supporting_reasoning=(
            f"Model estimates a {prob:.1f}% probability that {company.name} ({symbol}) will outperform "
            f"NIFTY 50 over {start_date} to {end_date}. Relative 4-week momentum is {rel_momentum:+.2f}%, "
            f"technical trend is {technicals.trend}, and Judge stance is {judge.overall_stance}."
        ),
        positive_indicators=positives,
        negative_indicators=negatives,
        key_risks=judge.key_risks[:3],
        uncertainty_disclosure=(
            "This probability is an evidence-weighted heuristic estimate, NOT a guaranteed return or "
            "statistically calibrated predictive certainty."
        ),
        calibration_note=(
            f"Historical 90-day rolling backtest: {bt_acc}% directional match across {bt_windows} windows; "
            "live 28-day out-of-sample sample size remains small."
            if bt_acc is not None
            else "Historical calibration disclosure: Live 4-week outcome tracking is active; sample size of resolved 28-day forecasts is currently insufficient for empirical calibration curves."
        ),
        backtest_directional_accuracy_pct=bt_acc,
        backtest_sample_windows=bt_windows,
        data_timestamp=market_data.timestamp,
        outcome_status="pending",
    )
