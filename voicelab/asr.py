"""Day 1: ASR Word Error Rate (WER), Character Error Rate (CER), and domain entity recall."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Sequence, TypeVar

T = TypeVar("T")

_POLICY_CODE_RE = re.compile(r"\b[A-Z]{2,5}-\d{3,6}[A-Z0-9]?\b")
_CURRENCY_RE = re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\$\d+(?:\.\d{2})?")
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)


def normalize_transcript(text: str) -> str:
    """Normalize transcript for WER/CER evaluation (lowercase, strip punctuation, collapse spaces)."""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def levenshtein_distance(seq_a: Sequence[T], seq_b: Sequence[T]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) on normalized transcripts."""
    ref_words = normalize_transcript(reference).split()
    hyp_words = normalize_transcript(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(levenshtein_distance(ref_words, hyp_words) / len(ref_words), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) on normalized transcripts."""
    ref_chars = list(normalize_transcript(reference))
    hyp_chars = list(normalize_transcript(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return round(levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars), 4)


def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract domain-critical entities: alphanumeric reference/policy codes, currency amounts, and dates."""
    policy_codes = sorted(set(m.group(0).upper() for m in _POLICY_CODE_RE.finditer(text)))
    currency_amounts = sorted(set(m.group(0).replace(",", "") for m in _CURRENCY_RE.finditer(text)))
    dates = sorted(set(m.group(0).strip().lower() for m in _DATE_RE.finditer(text)))
    return {
        "policy_codes": policy_codes,
        "currency_amounts": currency_amounts,
        "dates": dates,
    }


@dataclass(frozen=True)
class ASRResult:
    wer: float
    cer: float
    entity_recall: float
    expected_entities: List[str]
    missing_entities: List[str]
    low_wer_masks_entity_error: bool
    passed: bool


def evaluate_asr_sample(
    reference: str,
    hypothesis: str,
    max_wer: float = 0.08,
    min_entity_recall: float = 1.0,
) -> ASRResult:
    """Evaluate both lexical WER/CER and domain-critical slot recall."""
    wer = compute_wer(reference, hypothesis)
    cer = compute_cer(reference, hypothesis)

    ref_ent = extract_entities(reference)
    hyp_ent = extract_entities(hypothesis)

    expected: List[str] = []
    missing: List[str] = []
    for category, ref_vals in ref_ent.items():
        hyp_set = set(hyp_ent.get(category, []))
        for val in ref_vals:
            tag = f"{category}:{val}"
            expected.append(tag)
            if val not in hyp_set:
                missing.append(tag)

    entity_recall = 1.0 if not expected else round((len(expected) - len(missing)) / len(expected), 4)
    low_wer_masks = wer <= max_wer and entity_recall < min_entity_recall
    passed = wer <= max_wer and entity_recall >= min_entity_recall

    return ASRResult(
        wer=wer,
        cer=cer,
        entity_recall=entity_recall,
        expected_entities=expected,
        missing_entities=missing,
        low_wer_masks_entity_error=low_wer_masks,
        passed=passed,
    )
