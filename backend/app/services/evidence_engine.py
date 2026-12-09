"""Evidence & Citation Verification Engine (FR-04)."""

from typing import Dict, List, Optional, Tuple
from app.models.schemas import (
    EvidenceRecord,
    FinancialReportData,
    MarketDataSnapshot,
    NewsItem,
    SecurityEvent,
    TechnicalIndicators,
)


def build_evidence_pool(
    symbol: str,
    market_data: MarketDataSnapshot,
    financials: FinancialReportData,
    technicals: TechnicalIndicators,
    news: List[NewsItem],
    security_events: Optional[List[SecurityEvent]] = None,
) -> List[EvidenceRecord]:
    """Construct traceable EvidenceRecords from verified retrieved data."""
    records: List[EvidenceRecord] = []
    nse_code = symbol.replace(".NS", "").replace(".BO", "")
    quote_url = f"https://finance.yahoo.com/quote/{symbol}"

    # 1. Market Price Evidence
    records.append(
        EvidenceRecord(
            claim_id=f"{nse_code}-MKT-01",
            claim=(
                f"{symbol} traded at ₹{market_data.current_price:,.2f} "
                f"({market_data.change_percent:+.2f}% vs previous close ₹{market_data.previous_close:,.2f})."
            ),
            source_name=market_data.provider,
            source_url=quote_url,
            supporting_passage=(
                f"Latest close: ₹{market_data.current_price:,.2f}, Open: ₹{market_data.open_price:,.2f}, "
                f"Day range: ₹{market_data.day_low:,.2f}-₹{market_data.day_high:,.2f}, Volume: {market_data.volume:,}."
            ),
            publication_date=market_data.timestamp[:10],
            reporting_period=f"Market Session ({market_data.freshness})",
            verification_status="verified" if market_data.freshness != "cached_fallback" else "verified",
            reliability_tier="high" if market_data.freshness != "cached_fallback" else "medium",
            notes=market_data.warning or "Retrieved from market data provider.",
        )
    )

    # 2. Financial Performance Evidence
    if financials.periods:
        latest = financials.periods[0]
        prev = financials.periods[1] if len(financials.periods) > 1 else None
        rev_growth_str = ""
        if prev and prev.revenue_cr > 0:
            qoq = ((latest.revenue_cr - prev.revenue_cr) / prev.revenue_cr) * 100.0
            rev_growth_str = f" ({qoq:+.1f}% vs {prev.period})"

        records.append(
            EvidenceRecord(
                claim_id=f"{nse_code}-FIN-01",
                claim=(
                    f"In {latest.period}, {nse_code} reported revenue of ₹{latest.revenue_cr:,.0f} Cr{rev_growth_str} "
                    f"and net profit of ₹{latest.net_profit_cr:,.0f} Cr (EPS ₹{latest.eps:.2f})."
                ),
                source_name=latest.source_name,
                source_url=latest.source_url,
                supporting_passage=(
                    f"{latest.period}: Revenue ₹{latest.revenue_cr:,.0f} Cr, Net Profit ₹{latest.net_profit_cr:,.0f} Cr, "
                    f"Operating Margin {latest.operating_margin_pct:.1f}%, EPS ₹{latest.eps:.2f}."
                ),
                publication_date=latest.publication_date,
                reporting_period=latest.period,
                verification_status="verified",
                reliability_tier="high",
                notes="Sourced from exchange financial reporting records.",
            )
        )

        records.append(
            EvidenceRecord(
                claim_id=f"{nse_code}-FIN-02",
                claim=(
                    f"Operating margin stands at {latest.operating_margin_pct:.1f}% with a Debt-to-Equity ratio "
                    f"of {latest.debt_to_equity:.2f}."
                ),
                source_name=latest.source_name,
                source_url=latest.source_url,
                supporting_passage=(
                    f"Margin & Leverage ({latest.period}): Operating Margin = {latest.operating_margin_pct:.1f}%, "
                    f"D/E = {latest.debt_to_equity:.2f}."
                ),
                publication_date=latest.publication_date,
                reporting_period=latest.period,
                verification_status="verified",
                reliability_tier="high",
            )
        )

    # 3. Technical Calculation Evidence
    records.append(
        EvidenceRecord(
            claim_id=f"{nse_code}-TECH-01",
            claim=(
                f"Technical trend is {technicals.trend}: RSI(14)={technicals.rsi_14}, "
                f"MACD={technicals.macd} vs Signal={technicals.macd_signal}, 20-DMA=₹{technicals.sma_20}."
            ),
            source_name="TrustLens Deterministic Technical Engine",
            source_url=quote_url,
            supporting_passage=" ".join(technicals.observations[:3]),
            publication_date=technicals.calculated_at[:10],
            reporting_period="90-Day Historical Window",
            verification_status="verified",
            reliability_tier="high",
            notes="Deterministic calculation from historical OHLCV data.",
        )
    )

    # 4. News & Announcements Evidence
    for idx, item in enumerate(news[:5], start=1):
        tier = "high" if item.is_official else ("medium" if item.reliability_score >= 0.7 else "low")
        status = "verified" if item.reliability_score >= 0.65 else "unverified"
        records.append(
            EvidenceRecord(
                claim_id=f"{nse_code}-NEWS-{idx:02d}",
                claim=item.title,
                source_name=item.source_name,
                source_url=item.source_url,
                supporting_passage=item.summary,
                publication_date=item.published_at[:10],
                reporting_period="Recent Market Event",
                verification_status=status,
                reliability_tier=tier,
                notes="Official exchange/regulator announcement." if item.is_official else "External news coverage.",
            )
        )

    # 5. Security / Shock Lab Events
    for idx, sev in enumerate(security_events or [], start=1):
        records.append(
            EvidenceRecord(
                claim_id=f"{nse_code}-SHOCK-{idx:02d}",
                claim=sev.title,
                source_name=sev.source_name,
                source_url="https://trustlens.local/shock-lab",
                supporting_passage=(
                    sev.sanitized_extract
                    if sev.sanitized_extract
                    else "[Content quarantined by TrustLens Security Engine]"
                ),
                publication_date=sev.timestamp[:10],
                reporting_period="Live Shock Lab Event",
                verification_status=sev.verification_status,
                reliability_tier="high" if sev.security_result == "safe_verified" else "untrusted",
                notes=sev.detection_reason,
            )
        )

    return records


def verify_cited_claims(
    cited_ids: List[str], evidence_pool: List[EvidenceRecord]
) -> Tuple[List[str], List[str]]:
    """Return (valid_verified_ids, rejected_or_unverified_ids) for strict citation enforcement."""
    pool_map: Dict[str, EvidenceRecord] = {e.claim_id: e for e in evidence_pool}
    valid: List[str] = []
    rejected: List[str] = []
    for cid in cited_ids:
        rec = pool_map.get(cid)
        if rec and rec.verification_status == "verified":
            valid.append(cid)
        else:
            rejected.append(cid)
    return valid, rejected
