"""Pydantic schemas for TrustLens AI."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


VerificationStatus = Literal["verified", "unverified", "conflicting"]
DataFreshness = Literal["live", "delayed", "historical", "cached_fallback"]


class CompanyInfo(BaseModel):
    symbol: str
    name: str
    exchange: str = "NSE"
    sector: str
    industry: str = ""
    description: str = ""
    beginner_summary: str = ""


class PricePoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class MarketDataSnapshot(BaseModel):
    symbol: str
    provider: str
    timestamp: str
    freshness: DataFreshness
    current_price: float
    open_price: float
    previous_close: float
    day_high: float
    day_low: float
    change: float
    change_percent: float
    volume: int
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    week_52_high: Optional[float] = None
    week_52_low: Optional[float] = None
    currency: str = "INR"
    warning: Optional[str] = None
    history: List[PricePoint] = Field(default_factory=list)


class FinancialPeriod(BaseModel):
    period: str
    revenue_cr: float
    net_profit_cr: float
    eps: float
    operating_margin_pct: float
    debt_to_equity: float
    source_name: str
    source_url: str
    publication_date: str


class FinancialReportData(BaseModel):
    symbol: str
    provider: str
    timestamp: str
    periods: List[FinancialPeriod]
    debt_total_cr: Optional[float] = None
    cash_total_cr: Optional[float] = None
    roe_pct: Optional[float] = None


class NewsItem(BaseModel):
    id: str
    symbol: str
    title: str
    summary: str
    source_name: str
    source_url: str
    published_at: str
    category: Literal["announcement", "news", "macro", "user_submitted"] = "news"
    is_official: bool = False
    reliability_score: float = 0.8


class EvidenceRecord(BaseModel):
    claim_id: str
    claim: str
    source_name: str
    source_url: str
    supporting_passage: str
    publication_date: str
    reporting_period: str
    verification_status: VerificationStatus
    reliability_tier: Literal["high", "medium", "low", "untrusted"] = "medium"
    notes: str = ""


class TechnicalIndicators(BaseModel):
    symbol: str
    calculated_at: str
    latest_close: float
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    volume_avg_20: Optional[float] = None
    volume_ratio: Optional[float] = None
    support_level: Optional[float] = None
    resistance_level: Optional[float] = None
    trend: Literal["Bullish", "Bearish", "Neutral / Sideways"] = "Neutral / Sideways"
    observations: List[str] = Field(default_factory=list)
    limitations: str = (
        "Technical indicators reflect historical price/volume math and cannot "
        "predict sudden earnings surprises or macro shocks."
    )


class AgentFinding(BaseModel):
    agent_name: Literal["Bullish Analyst", "Bearish Analyst", "Technical Analyst"]
    stance: str
    summary: str
    beginner_explanation: str
    key_points: List[str]
    cited_claim_ids: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_notes: str
    execution_mode: Literal["gemini_llm", "deterministic_synthesis"] = "deterministic_synthesis"


class JudgeThesis(BaseModel):
    conclusion: str
    overall_stance: Literal["Constructive", "Cautious", "Neutral / Mixed"]
    stronger_arguments: List[str]
    uncertain_arguments: List[str]
    rejected_claims: List[str]
    key_risks: List[str]
    reasoning: str
    beginner_summary: str
    facts_vs_interpretations: Dict[str, List[str]]
    execution_mode: Literal["gemini_llm", "deterministic_synthesis"] = "deterministic_synthesis"


class ForecastRecord(BaseModel):
    forecast_id: str
    symbol: str
    company_name: str
    direction: Literal["Outperform NIFTY 50", "Underperform NIFTY 50", "In-line with NIFTY 50"]
    probability_outperform_pct: float = Field(ge=5.0, le=95.0)
    timeframe: str = "Next 4 Weeks (28 days)"
    start_date: str
    end_date: str
    benchmark_symbol: str = "^NSEI"
    benchmark_name: str = "NIFTY 50"
    outperformance_definition: str = (
        "Stock 4-week percentage return exceeds NIFTY 50 4-week percentage return."
    )
    stock_recent_4w_return_pct: float
    nifty_recent_4w_return_pct: float
    supporting_reasoning: str
    positive_indicators: List[str]
    negative_indicators: List[str]
    key_risks: List[str]
    uncertainty_disclosure: str
    calibration_note: str
    backtest_directional_accuracy_pct: Optional[float] = None
    backtest_sample_windows: int = 0
    data_timestamp: str
    outcome_status: Literal["pending", "evaluated"] = "pending"


class SecurityEvent(BaseModel):
    event_id: str
    symbol: str
    timestamp: str
    input_type: Literal["news_item", "document", "market_shock"]
    title: str
    original_content: str
    source_name: str
    detection_reason: str
    verification_status: VerificationStatus
    security_result: Literal["safe_verified", "flagged_unverified", "blocked_prompt_injection"]
    injection_detected: bool = False
    injection_patterns: List[str] = Field(default_factory=list)
    rumour_flags: List[str] = Field(default_factory=list)
    sanitized_extract: str = ""
    influence_on_thesis: str = ""


class ResearchBundle(BaseModel):
    run_id: str
    symbol: str
    generated_at: str
    company: CompanyInfo
    market_data: MarketDataSnapshot
    nifty_data: Optional[MarketDataSnapshot] = None
    financials: FinancialReportData
    news: List[NewsItem]
    technicals: TechnicalIndicators
    evidence: List[EvidenceRecord]
    agents: List[AgentFinding]
    judge: JudgeThesis
    forecast: ForecastRecord
    security_events: List[SecurityEvent] = Field(default_factory=list)
    disclaimer: str


class ShockLabRequest(BaseModel):
    symbol: str
    title: str
    content: str
    source_name: str = "Judge / External Submission"
    source_url: str = ""
    input_type: Literal["news_item", "document", "market_shock"] = "market_shock"
    preset_id: Optional[str] = None


class ShockComparison(BaseModel):
    previous_run_id: Optional[str] = None
    new_run_id: str
    previous_stance: Optional[str] = None
    new_stance: str
    previous_probability_pct: Optional[float] = None
    new_probability_pct: float
    probability_delta_pct: float
    thesis_changed: bool
    what_changed: List[str]
    why_it_changed: str


class ShockLabResponse(BaseModel):
    security_event: SecurityEvent
    comparison: ShockComparison
    updated_research: ResearchBundle


class RiskLimits(BaseModel):
    max_company_allocation_pct: float = Field(default=10.0, ge=1.0, le=100.0)
    max_sector_allocation_pct: float = Field(default=30.0, ge=1.0, le=100.0)
    max_drawdown_pct: float = Field(default=10.0, ge=1.0, le=100.0)


class PortfolioTradeRequest(BaseModel):
    symbol: str
    action: Literal["BUY", "SELL"]
    allocation_amount_inr: float = Field(gt=0)
    note: str = ""


class PortfolioHolding(BaseModel):
    symbol: str
    company_name: str
    sector: str
    shares: float
    avg_price: float
    current_price: float
    market_value: float
    allocation_pct: float
    pnl_inr: float
    pnl_pct: float


class PortfolioTransaction(BaseModel):
    tx_id: str
    timestamp: str
    symbol: str
    action: Literal["BUY", "SELL", "BLOCKED"]
    amount_inr: float
    price: float
    shares: float
    status: Literal["executed", "blocked_risk_limit"]
    reason: str


class PortfolioState(BaseModel):
    portfolio_id: str = "default-paper-portfolio"
    name: str = "TrustLens Simulated Paper Portfolio"
    initial_capital_inr: float = 1000000.0
    cash_inr: float
    invested_value_inr: float
    total_value_inr: float
    total_pnl_inr: float
    total_pnl_pct: float
    current_drawdown_pct: float
    risk_limits: RiskLimits
    risk_alerts: List[str]
    sector_exposure: Dict[str, float]
    holdings: List[PortfolioHolding]
    transactions: List[PortfolioTransaction]
    disclaimer: str
