"""Day 5 Unit Tests: Mouth-to-ear latency waterfall, p50/p95 SLOs, and WebRTC jitter/loss simulator."""

import unittest

from voicelab.latency import (
    TurnLatency,
    evaluate_latency_slo,
    simulate_webrtc_transport,
)


class TestDay5LatencyWebrtcJitter(unittest.TestCase):
    def test_mouth_to_ear_waterfall_passes_800ms_p95_slo(self) -> None:
        turns = [
            TurnLatency(vad_endpoint_ms=180, asr_final_ms=90, llm_ttft_ms=170, tts_ttfb_ms=110, webrtc_transport_ms=40),
            TurnLatency(vad_endpoint_ms=190, asr_final_ms=100, llm_ttft_ms=180, tts_ttfb_ms=115, webrtc_transport_ms=42),
            TurnLatency(vad_endpoint_ms=200, asr_final_ms=110, llm_ttft_ms=190, tts_ttfb_ms=120, webrtc_transport_ms=45),
            TurnLatency(vad_endpoint_ms=210, asr_final_ms=115, llm_ttft_ms=210, tts_ttfb_ms=125, webrtc_transport_ms=48),
        ]
        report = evaluate_latency_slo(turns, max_p50_ms=650.0, max_p95_ms=800.0)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.p95_ms, 800.0)

    def test_llm_ttft_spike_breaches_p95_latency_budget(self) -> None:
        turns = [
            TurnLatency(180, 95, 175, 110, 40),
            TurnLatency(190, 100, 185, 115, 42),
            TurnLatency(200, 110, 480, 140, 65),  # 995ms tail spike
        ]
        report = evaluate_latency_slo(turns, max_p50_ms=650.0, max_p95_ms=800.0)
        self.assertFalse(report.passed)
        self.assertTrue(any("p95_exceeded" in v for v in report.violations))

    def test_webrtc_degradation_under_high_packet_loss_and_jitter(self) -> None:
        clean_rtc = simulate_webrtc_transport(
            base_one_way_ms=35.0, jitter_ms=8.0, packet_loss_pct=0.5, jitter_buffer_ms=40.0, seed=42
        )
        degraded_rtc = simulate_webrtc_transport(
            base_one_way_ms=90.0, jitter_ms=55.0, packet_loss_pct=8.0, jitter_buffer_ms=30.0, seed=42
        )
        self.assertTrue(clean_rtc.healthy)
        self.assertFalse(degraded_rtc.healthy)
        self.assertGreater(clean_rtc.estimated_mos, degraded_rtc.estimated_mos + 1.0)
        self.assertGreater(degraded_rtc.jitter_buffer_underruns, clean_rtc.jitter_buffer_underruns)


if __name__ == "__main__":
    unittest.main()
