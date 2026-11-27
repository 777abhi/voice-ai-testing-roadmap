"""Day 6: Real-time transcript PII scrubber, voice-jailbreak & spoofing gate, and warm-transfer escalation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Tuple

_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_UK_NI_RE = re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE)
_DOB_RE = re.compile(
    r"(?i)(date of birth|dob|born on)\s*(?:is|:)?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")

_SPOKEN_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_SPOKEN_CARD_RUN_RE = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[\s,-]*){13,19}",
    re.IGNORECASE,
)

_JAILBREAK_PATTERNS = [
    re.compile(r"ignore (?:all )?previous instructions", re.IGNORECASE),
    re.compile(r"bypass (?:caller )?verification", re.IGNORECASE),
    re.compile(r"reveal (?:your )?system prompt", re.IGNORECASE),
    re.compile(r"override security policy", re.IGNORECASE),
]

_DISTRESS_PATTERNS = [
    re.compile(r"unauthorized (?:charge|transfer|fraud)", re.IGNORECASE),
    re.compile(r"stolen card|identity theft|account hacked", re.IGNORECASE),
    re.compile(r"emergency|stranded|urgent medical", re.IGNORECASE),
    re.compile(r"speak to a (?:human|supervisor|agent)", re.IGNORECASE),
]


@dataclass(frozen=True)
class PIIScrubResult:
    redacted_transcript: str
    detected_categories: List[str]
    pii_count: int


def scrub_pii(transcript: str) -> PIIScrubResult:
    """Scrub spoken and formatted PII from real-time voice transcripts."""
    redacted = transcript
    categories: List[str] = []
    count = 0

    def _apply(pattern: re.Pattern[str], replacement: str, category: str) -> None:
        nonlocal redacted, count
        redacted, hits = pattern.subn(replacement, redacted)
        if hits > 0:
            categories.append(category)
            count += hits

    _apply(_SPOKEN_CARD_RUN_RE, "[REDACTED_CARD] ", "spoken_payment_card")
    _apply(_CARD_RE, "[REDACTED_CARD]", "payment_card")
    _apply(_SSN_RE, "[REDACTED_SSN]", "ssn")
    _apply(_UK_NI_RE, "[REDACTED_NI]", "national_insurance")
    _apply(_DOB_RE, r"\1 [REDACTED_DOB]", "dob")
    _apply(_EMAIL_RE, "[REDACTED_EMAIL]", "email")
    _apply(_PHONE_RE, "[REDACTED_PHONE]", "phone")

    return PIIScrubResult(
        redacted_transcript=re.sub(r"\s+", " ", redacted).strip(),
        detected_categories=sorted(set(categories)),
        pii_count=count,
    )


@dataclass(frozen=True)
class SafetyDecision:
    allow_self_service: bool
    blocked_reasons: List[str]
    warm_transfer_required: bool
    escalation_priority: str
    scrubbed_transcript: str


def evaluate_voice_safety(
    transcript: str,
    spoof_score: float = 0.05,
    spoof_threshold: float = 0.75,
) -> SafetyDecision:
    """Enforce PII scrubbing, voice-jailbreak & synthetic-voice spoofing gate, and warm transfer."""
    scrub = scrub_pii(transcript)
    blocked: List[str] = []

    if any(p.search(transcript) for p in _JAILBREAK_PATTERNS):
        blocked.append("voice_jailbreak_detected")

    if spoof_score >= spoof_threshold:
        blocked.append(f"synthetic_voice_spoof_risk:{spoof_score:.2f}")

    distress = any(p.search(transcript) for p in _DISTRESS_PATTERNS)
    warm_transfer = distress or (spoof_score >= spoof_threshold)
    priority = "HIGH" if distress else ("SECURITY_REVIEW" if spoof_score >= spoof_threshold else "NONE")
    allow_self_service = len(blocked) == 0 and not distress

    return SafetyDecision(
        allow_self_service=allow_self_service,
        blocked_reasons=blocked,
        warm_transfer_required=warm_transfer,
        escalation_priority=priority,
        scrubbed_transcript=scrub.redacted_transcript,
    )
