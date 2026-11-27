"""Day 3 Unit Tests: Energy-based VAD, false-trigger rate, hesitation tolerance, and endpointing."""

import unittest

from voicelab.audio import generate_speech_envelope_pcm, generate_white_noise_pcm
from voicelab.vad import (
    VADConfig,
    compute_false_trigger_rate,
    detect_endpoints,
    evaluate_vad_behavior,
)


class TestDay3VadEndpointing(unittest.TestCase):
    def setUp(self) -> None:
        self.sr = 16000
        self.noise = generate_white_noise_pcm(1.0, sample_rate=self.sr, amplitude=0.03, seed=99)
        part1 = generate_speech_envelope_pcm(0.5, sample_rate=self.sr, amplitude=0.6)
        hesitation_600ms = [0] * int(self.sr * 0.6)
        part2 = generate_speech_envelope_pcm(0.5, sample_rate=self.sr, amplitude=0.6)
        trailing_silence = [0] * int(self.sr * 0.9)
        self.hesitation_utterance = part1 + hesitation_600ms + part2 + trailing_silence

    def test_false_trigger_rate_on_background_noise_is_near_zero(self) -> None:
        cfg = VADConfig(frame_ms=20, energy_threshold=1500.0, silence_timeout_ms=700)
        ftr = compute_false_trigger_rate(self.noise, sample_rate=self.sr, config=cfg)
        self.assertLessEqual(ftr, 0.05)

    def test_600ms_mid_sentence_hesitation_does_not_trigger_premature_cutoff(self) -> None:
        cfg = VADConfig(frame_ms=20, energy_threshold=1500.0, silence_timeout_ms=700)
        report = evaluate_vad_behavior(
            self.noise,
            self.hesitation_utterance,
            sample_rate=self.sr,
            config=cfg,
            max_false_trigger_rate=0.05,
            max_endpoint_latency_ms=800,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.segment_count, 1)
        self.assertFalse(report.premature_cutoff_detected)
        self.assertEqual(report.endpoint_latency_ms, 700)

    def test_aggressive_300ms_timeout_causes_premature_cutoff(self) -> None:
        aggressive_cfg = VADConfig(frame_ms=20, energy_threshold=1500.0, silence_timeout_ms=300)
        segments = detect_endpoints(self.hesitation_utterance, sample_rate=self.sr, config=aggressive_cfg)
        self.assertGreater(len(segments), 1)
        report = evaluate_vad_behavior(
            self.noise,
            self.hesitation_utterance,
            sample_rate=self.sr,
            config=aggressive_cfg,
        )
        self.assertFalse(report.passed)
        self.assertTrue(report.premature_cutoff_detected)


if __name__ == "__main__":
    unittest.main()
