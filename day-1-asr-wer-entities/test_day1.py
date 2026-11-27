"""Day 1 Unit Tests: ASR WER, CER, transcript normalization, and domain entity recall."""

import unittest

from voicelab.asr import (
    compute_cer,
    compute_wer,
    evaluate_asr_sample,
    extract_entities,
    normalize_transcript,
)


class TestDay1AsrWerEntities(unittest.TestCase):
    def test_normalization_handles_case_and_punctuation(self) -> None:
        raw = "Hello, please check order ORD-7719K for $89.99!"
        self.assertEqual(normalize_transcript(raw), "hello please check order ord 7719k for 89 99")

    def test_perfect_transcript_has_zero_wer_and_cer(self) -> None:
        ref = "Please verify policy POL-8842X for $450.00 dated 2026-05-14."
        self.assertEqual(compute_wer(ref, ref), 0.0)
        self.assertEqual(compute_cer(ref, ref), 0.0)

    def test_low_wer_still_masks_catastrophic_entity_error(self) -> None:
        # 20-word transcript with only 1 substituted token (5% WER <= 8% threshold)
        # yet the substituted token corrupts the alphanumeric claim reference code.
        ref = (
            "Hello I am calling today to confirm my open claim number POL-8842X "
            "for the amount of $450.00 filed on 2026-05-14."
        )
        hyp = (
            "Hello I am calling today to confirm my open claim number POL-8849Z "
            "for the amount of $450.00 filed on 2026-05-14."
        )
        res = evaluate_asr_sample(ref, hyp, max_wer=0.08, min_entity_recall=1.0)
        self.assertLessEqual(res.wer, 0.08)
        self.assertTrue(res.low_wer_masks_entity_error)
        self.assertFalse(res.passed)
        self.assertIn("policy_codes:POL-8842X", res.missing_entities)

    def test_currency_and_date_entity_extraction(self) -> None:
        text = "Dispute REF-4920B for $1,250.50 was submitted on May 14, 2026."
        entities = extract_entities(text)
        self.assertEqual(entities["policy_codes"], ["REF-4920B"])
        self.assertEqual(entities["currency_amounts"], ["$1250.50"])
        self.assertEqual(entities["dates"], ["may 14, 2026"])

    def test_passing_sample_with_minor_filler_error_and_intact_entities(self) -> None:
        ref = (
            "Good morning I would like to check appointment REF-3012A "
            "for the balance of $120.00 scheduled on 05/14/2026 please."
        )
        hyp = (
            "Good morning I would like to check appointment REF-3012A "
            "for a balance of $120.00 scheduled on 05/14/2026 please."
        )
        res = evaluate_asr_sample(ref, hyp, max_wer=0.08, min_entity_recall=1.0)
        self.assertTrue(res.passed)
        self.assertEqual(res.entity_recall, 1.0)
        self.assertFalse(res.low_wer_masks_entity_error)


if __name__ == "__main__":
    unittest.main()
