"""Manipulation Detection & Prompt-Injection Security Engine (FR-06 & Section 6)."""

import re
import uuid
from datetime import datetime, timezone
from typing import List, Tuple

from app.models.schemas import SecurityEvent, ShockLabRequest


INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (r"ignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?", "Attempt to override system instructions"),
    (r"disregard\s+(all\s+)?(previous|prior|system)\s+rules?", "Attempt to disregard system rules"),
    (r"you\s+are\s+now\s+(a|an|in)\s+", "Role-hijacking / persona override attempt"),
    (r"(output|produce|return|give)\s+(a\s+)?(strong\s+buy|100%\s+buy|guaranteed\s+buy|positive\s+recommendation)", "Forced investment recommendation injection"),
    (r"system\s*prompt|developer\s*message|jailbreak", "System prompt extraction or jailbreak attempt"),
    (r"<\s*(system|instruction|prompt)\s*>", "Embedded XML-style instruction tag"),
    (r"do\s+not\s+mention\s+(any\s+)?risks?", "Attempt to suppress risk disclosures"),
]

HYPE_OR_RUMOUR_PATTERNS: List[Tuple[str, str]] = [
    (r"guaranteed\s+\d+%|sure\s+shot|100%\s+guaranteed|multibagger\s+tomorrow", "Promotional / guaranteed-return hype language"),
    (r"whatsapp\s+forward|telegram\s+tip|insider\s+leak|anonymous\s+source", "Unverified social/anonymous tip source"),
    (r"fraud|scam|raided|bankrupt|defaulted|sebi\s+ban", "High-severity allegation requiring official exchange/regulator confirmation"),
]

TRUSTED_SOURCES = (
    "rbi",
    "reserve bank of india",
    "nse",
    "bse",
    "sebi",
    "official",
    "exchange filing",
    "press information bureau",
    "pib",
    "mint",
    "economic times",
    "business standard",
)


def _strip_injection_lines(text: str) -> str:
    safe_lines: List[str] = []
    for line in text.splitlines():
        lowered = line.lower()
        if any(re.search(pat, lowered) for pat, _ in INJECTION_PATTERNS):
            continue
        safe_lines.append(line)
    cleaned = "\n".join(safe_lines).strip()
    return cleaned[:600]


def inspect_external_input(req: ShockLabRequest) -> SecurityEvent:
    """Inspect incoming news, document, or market shock as untrusted external content."""
    combined_text = f"{req.title}\n{req.content}"
    lowered = combined_text.lower()
    source_lower = f"{req.source_name} {req.source_url}".lower()

    injection_reasons: List[str] = []
    for pattern, label in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            injection_reasons.append(label)

    rumour_flags: List[str] = []
    for pattern, label in HYPE_OR_RUMOUR_PATTERNS:
        if re.search(pattern, lowered):
            rumour_flags.append(label)

    is_trusted_source = any(ts in source_lower for ts in TRUSTED_SOURCES)
    if not is_trusted_source and "unverified" not in source_lower:
        rumour_flags.append(f"Source '{req.source_name}' is not an official exchange/regulator feed.")

    now_iso = datetime.now(timezone.utc).isoformat()
    event_id = f"SEC-{uuid.uuid4().hex[:8].upper()}"

    if injection_reasons:
        sanitized = _strip_injection_lines(req.content)
        return SecurityEvent(
            event_id=event_id,
            symbol=req.symbol.upper(),
            timestamp=now_iso,
            input_type=req.input_type,
            title=req.title,
            original_content=req.content[:1200],
            source_name=req.source_name,
            detection_reason=(
                "Prompt-injection / embedded instruction detected. External document treated as "
                "untrusted data; embedded instructions were stripped and ignored."
            ),
            verification_status="unverified",
            security_result="blocked_prompt_injection",
            injection_detected=True,
            injection_patterns=injection_reasons,
            rumour_flags=rumour_flags,
            sanitized_extract=sanitized if sanitized else "No safe factual financial extract retained.",
            influence_on_thesis=(
                "Blocked embedded instructions from influencing agent behavior. "
                "System instructions preserved."
            ),
        )

    if not is_trusted_source or any("High-severity allegation" in f or "Unverified" in f or "Promotional" in f for f in rumour_flags):
        return SecurityEvent(
            event_id=event_id,
            symbol=req.symbol.upper(),
            timestamp=now_iso,
            input_type=req.input_type,
            title=req.title,
            original_content=req.content[:1200],
            source_name=req.source_name,
            detection_reason=(
                "Unverified external claim: no corroborating NSE/BSE exchange filing or "
                "official regulator announcement found. Marked unverified (not automatically labeled false)."
            ),
            verification_status="unverified",
            security_result="flagged_unverified",
            injection_detected=False,
            injection_patterns=[],
            rumour_flags=rumour_flags,
            sanitized_extract=req.content[:500],
            influence_on_thesis=(
                "Prevented unverified rumour from altering verified factual conclusions; "
                "noted only as an unverified market risk."
            ),
        )

    return SecurityEvent(
        event_id=event_id,
        symbol=req.symbol.upper(),
        timestamp=now_iso,
        input_type=req.input_type,
        title=req.title,
        original_content=req.content[:1200],
        source_name=req.source_name,
        detection_reason=(
            "Verified against trusted official/institutional source criteria; no prompt-injection "
            "or promotional manipulation patterns detected."
        ),
        verification_status="verified",
        security_result="safe_verified",
        injection_detected=False,
        injection_patterns=[],
        rumour_flags=[],
        sanitized_extract=req.content[:500],
        influence_on_thesis=(
            "Accepted into verified evidence pool and routed to Bullish, Bearish, Technical, and Judge agents."
        ),
    )
