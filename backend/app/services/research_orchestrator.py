"""End-to-end Research Orchestrator & Shock Lab before/after comparison."""

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from app.config import EDUCATIONAL_DISCLAIMER
from app.db.database import (
    get_latest_research_run,
    list_security_events,
    save_research_run,
    save_security_event,
)
from app.models.schemas import (
    ResearchBundle,
    SecurityEvent,
    ShockComparison,
    ShockLabRequest,
    ShockLabResponse,
)
from app.services.agents import run_multi_agent_research
from app.services.evidence_engine import build_evidence_pool
from app.services.forecast_engine import generate_forecast
from app.services.market_data import (
    fetch_financials,
    fetch_market_data,
    fetch_news,
    get_company_info,
)
from app.services.security_engine import inspect_external_input
from app.services.technicals import compute_technicals


def run_company_research(
    symbol: str,
    extra_security_events: Optional[List[SecurityEvent]] = None,
    trigger_type: str = "standard",
) -> ResearchBundle:
    sym = symbol.strip().upper()
    company = get_company_info(sym)
    market_data = fetch_market_data(sym)
    nifty_data = fetch_market_data("^NSEI")
    financials = fetch_financials(sym)
    news = fetch_news(sym)
    technicals = compute_technicals(market_data)

    # Combine prior security events for this symbol + any new shock event
    prior_raw = list_security_events(symbol=sym, limit=5)
    prior_events = [SecurityEvent(**ev) for ev in prior_raw]
    all_sec_events = list(extra_security_events or [])
    seen_ids = {e.event_id for e in all_sec_events}
    for pe in prior_events:
        if pe.event_id not in seen_ids:
            all_sec_events.append(pe)

    evidence = build_evidence_pool(
        symbol=sym,
        market_data=market_data,
        financials=financials,
        technicals=technicals,
        news=news,
        security_events=all_sec_events,
    )

    agent_out = run_multi_agent_research(
        symbol=sym,
        company=company,
        market_data=market_data,
        financials=financials,
        technicals=technicals,
        evidence=evidence,
        security_events=all_sec_events,
    )

    forecast = generate_forecast(
        symbol=sym,
        company=company,
        market_data=market_data,
        nifty_data=nifty_data,
        financials=financials,
        technicals=technicals,
        agents=agent_out["agents"],
        judge=agent_out["judge"],
        security_events=all_sec_events,
    )

    run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
    bundle = ResearchBundle(
        run_id=run_id,
        symbol=sym,
        generated_at=datetime.now(timezone.utc).isoformat(),
        company=company,
        market_data=market_data,
        nifty_data=nifty_data,
        financials=financials,
        news=news,
        technicals=technicals,
        evidence=evidence,
        agents=agent_out["agents"],
        judge=agent_out["judge"],
        forecast=forecast,
        security_events=all_sec_events,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )

    save_research_run(run_id, sym, trigger_type, bundle.model_dump())
    return bundle


def run_shock_lab(req: ShockLabRequest) -> ShockLabResponse:
    sym = req.symbol.strip().upper()
    prev_dict = get_latest_research_run(sym)
    if prev_dict:
        prev_bundle = ResearchBundle(**prev_dict)
    else:
        prev_bundle = run_company_research(sym, trigger_type="baseline_before_shock")

    security_event = inspect_external_input(req)
    save_security_event(security_event.model_dump())

    updated_bundle = run_company_research(
        sym,
        extra_security_events=[security_event],
        trigger_type=f"shock_lab:{security_event.security_result}",
    )

    prev_prob = prev_bundle.forecast.probability_outperform_pct
    new_prob = updated_bundle.forecast.probability_outperform_pct
    delta = round(new_prob - prev_prob, 1)
    stance_changed = prev_bundle.judge.overall_stance != updated_bundle.judge.overall_stance
    thesis_changed = stance_changed or abs(delta) >= 1.0

    what_changed: List[str] = []
    if security_event.security_result == "blocked_prompt_injection":
        what_changed.append("Malicious / embedded instructions were blocked and stripped before agent execution.")
        what_changed.append(f"Forecast probability remained anchored ({prev_prob:.1f}% -> {new_prob:.1f}%).")
        why = (
            "TrustLens Security Engine detected instruction-like payloads inside external content, "
            "isolated them as untrusted data, and preserved system instructions."
        )
    elif security_event.security_result == "flagged_unverified":
        what_changed.append("External rumour was flagged as UNVERIFIED due to lack of official NSE/BSE/regulator confirmation.")
        what_changed.append(f"Thesis stance remained {updated_bundle.judge.overall_stance}; unverified claim excluded from verified facts.")
        why = (
            "TrustLens Evidence Engine prevents uncorroborated rumours from altering verified financial conclusions "
            "or forecast probabilities."
        )
    else:
        what_changed.append(f"Verified event '{security_event.title}' added to Evidence Pool.")
        what_changed.append(
            f"4-week NIFTY 50 outperformance probability updated: {prev_prob:.1f}% -> {new_prob:.1f}% ({delta:+.1f}%)."
        )
        if stance_changed:
            what_changed.append(
                f"Judge stance shifted from {prev_bundle.judge.overall_stance} to {updated_bundle.judge.overall_stance}."
            )
        why = (
            "The new event passed source verification and was evaluated by Bullish, Bearish, Technical, "
            "and Judge agents to update the thesis and forecast."
        )

    comparison = ShockComparison(
        previous_run_id=prev_bundle.run_id,
        new_run_id=updated_bundle.run_id,
        previous_stance=prev_bundle.judge.overall_stance,
        new_stance=updated_bundle.judge.overall_stance,
        previous_probability_pct=prev_prob,
        new_probability_pct=new_prob,
        probability_delta_pct=delta,
        thesis_changed=thesis_changed,
        what_changed=what_changed,
        why_it_changed=why,
    )

    return ShockLabResponse(
        security_event=security_event,
        comparison=comparison,
        updated_research=updated_bundle,
    )
