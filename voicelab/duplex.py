"""Day 4: Full-duplex voice agent state machine, barge-in cancellation, and AEC echo guard."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class VoiceState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


@dataclass(frozen=True)
class BargeInEvent:
    cancel_latency_ms: float
    flushed_chunks: int
    within_slo: bool


class FullDuplexAgent:
    """Deterministic full-duplex voice state machine with AEC self-interruption guard."""

    def __init__(
        self,
        barge_in_energy_threshold: float = 1500.0,
        max_cancel_latency_ms: float = 150.0,
    ) -> None:
        self.state: VoiceState = VoiceState.IDLE
        self.barge_in_energy_threshold = barge_in_energy_threshold
        self.max_cancel_latency_ms = max_cancel_latency_ms
        self.tts_buffer: List[str] = []
        self.played_chunks: List[str] = []
        self.state_history: List[VoiceState] = [VoiceState.IDLE]
        self.barge_in_events: List[BargeInEvent] = []
        self.aec_suppressed_count: int = 0

    def _transition(self, new_state: VoiceState) -> None:
        self.state = new_state
        self.state_history.append(new_state)

    def start_listening(self) -> None:
        if self.state not in (VoiceState.IDLE, VoiceState.SPEAKING, VoiceState.INTERRUPTED):
            raise RuntimeError(f"Cannot start listening from {self.state}")
        self._transition(VoiceState.LISTENING)

    def finish_user_turn(self) -> None:
        if self.state != VoiceState.LISTENING:
            raise RuntimeError(f"Cannot finish user turn from {self.state}")
        self._transition(VoiceState.THINKING)

    def start_speaking(self, tts_chunks: List[str]) -> None:
        if self.state != VoiceState.THINKING:
            raise RuntimeError(f"Cannot start speaking from {self.state}")
        self.tts_buffer = list(tts_chunks)
        self._transition(VoiceState.SPEAKING)

    def play_next_chunk(self) -> str | None:
        if self.state != VoiceState.SPEAKING or not self.tts_buffer:
            return None
        chunk = self.tts_buffer.pop(0)
        self.played_chunks.append(chunk)
        if not self.tts_buffer:
            self._transition(VoiceState.IDLE)
        return chunk

    def receive_mic_frame(
        self,
        energy: float,
        matches_aec_reference: bool = False,
        cancel_latency_ms: float = 85.0,
    ) -> bool:
        """Process an incoming microphone frame during playback.

        Returns True if a legitimate user barge-in triggered TTS cancellation.
        """
        if self.state != VoiceState.SPEAKING:
            return False

        if energy < self.barge_in_energy_threshold:
            return False

        # Acoustic Echo Cancellation (AEC) guard prevents self-interruption from agent's own TTS audio.
        if matches_aec_reference:
            self.aec_suppressed_count += 1
            return False

        flushed = len(self.tts_buffer)
        self.tts_buffer.clear()
        self._transition(VoiceState.INTERRUPTED)
        self.barge_in_events.append(
            BargeInEvent(
                cancel_latency_ms=cancel_latency_ms,
                flushed_chunks=flushed,
                within_slo=cancel_latency_ms < self.max_cancel_latency_ms,
            )
        )
        self._transition(VoiceState.LISTENING)
        return True
