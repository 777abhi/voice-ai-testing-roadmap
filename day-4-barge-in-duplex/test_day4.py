"""Day 4 Unit Tests: Full-duplex voice state machine, barge-in SLO, AEC guard, and buffer flush."""

import unittest

from voicelab.duplex import FullDuplexAgent, VoiceState


class TestDay4BargeInDuplex(unittest.TestCase):
    def test_aec_guard_prevents_self_interruption(self) -> None:
        agent = FullDuplexAgent(barge_in_energy_threshold=1500.0, max_cancel_latency_ms=150.0)
        agent.start_listening()
        agent.finish_user_turn()
        agent.start_speaking(["Hello, let me check your account.", "Your balance is $420."])

        # Agent's own TTS echo arrives at mic with high energy but matches AEC reference
        interrupted = agent.receive_mic_frame(energy=4500.0, matches_aec_reference=True)
        self.assertFalse(interrupted)
        self.assertEqual(agent.state, VoiceState.SPEAKING)
        self.assertEqual(agent.aec_suppressed_count, 1)
        self.assertEqual(len(agent.tts_buffer), 2)

    def test_user_barge_in_cancels_tts_within_150ms_and_flushes_stale_buffer(self) -> None:
        agent = FullDuplexAgent(barge_in_energy_threshold=1500.0, max_cancel_latency_ms=150.0)
        agent.start_listening()
        agent.finish_user_turn()
        agent.start_speaking(["chunk-1", "chunk-2", "chunk-3"])
        self.assertEqual(agent.play_next_chunk(), "chunk-1")

        # User barges in mid-response
        interrupted = agent.receive_mic_frame(
            energy=3800.0,
            matches_aec_reference=False,
            cancel_latency_ms=95.0,
        )
        self.assertTrue(interrupted)
        self.assertEqual(agent.state, VoiceState.LISTENING)
        self.assertEqual(len(agent.tts_buffer), 0)
        self.assertIsNone(agent.play_next_chunk())
        self.assertEqual(agent.barge_in_events[0].flushed_chunks, 2)
        self.assertTrue(agent.barge_in_events[0].within_slo)
        self.assertIn(VoiceState.INTERRUPTED, agent.state_history)

    def test_slow_barge_in_cancellation_breaches_150ms_slo(self) -> None:
        agent = FullDuplexAgent(barge_in_energy_threshold=1500.0, max_cancel_latency_ms=150.0)
        agent.start_listening()
        agent.finish_user_turn()
        agent.start_speaking(["chunk-a", "chunk-b"])
        agent.receive_mic_frame(energy=3200.0, matches_aec_reference=False, cancel_latency_ms=220.0)
        self.assertFalse(agent.barge_in_events[0].within_slo)


if __name__ == "__main__":
    unittest.main()
