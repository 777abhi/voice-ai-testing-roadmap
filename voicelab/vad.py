"""Day 3: Energy-based Voice Activity Detection (VAD), false-trigger rate, and endpointing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .audio import compute_rms


@dataclass(frozen=True)
class VADConfig:
    frame_ms: int = 20
    energy_threshold: float = 1200.0
    min_speech_frames: int = 3
    silence_timeout_ms: int = 700


@dataclass(frozen=True)
class EndpointSegment:
    start_ms: int
    speech_end_ms: int
    endpoint_emitted_ms: int

    @property
    def endpoint_latency_ms(self) -> int:
        return self.endpoint_emitted_ms - self.speech_end_ms


def classify_frames(
    samples: Sequence[int],
    sample_rate: int = 16000,
    config: VADConfig | None = None,
) -> List[bool]:
    """Classify fixed-duration audio frames as speech (True) or non-speech (False) via RMS energy."""
    cfg = config or VADConfig()
    frame_len = int(sample_rate * cfg.frame_ms / 1000)
    if frame_len <= 0:
        raise ValueError("frame_len must be positive")
    labels: List[bool] = []
    for idx in range(0, len(samples) - frame_len + 1, frame_len):
        frame = samples[idx : idx + frame_len]
        labels.append(compute_rms(frame) >= cfg.energy_threshold)
    return labels


def compute_false_trigger_rate(
    noise_samples: Sequence[int],
    sample_rate: int = 16000,
    config: VADConfig | None = None,
) -> float:
    """Compute fraction of background-noise frames falsely classified as speech."""
    labels = classify_frames(noise_samples, sample_rate=sample_rate, config=config)
    if not labels:
        return 0.0
    return round(sum(1 for flag in labels if flag) / len(labels), 4)


def detect_endpoints(
    samples: Sequence[int],
    sample_rate: int = 16000,
    config: VADConfig | None = None,
) -> List[EndpointSegment]:
    """Detect speech segments and endpoint trigger timestamps respecting silence_timeout_ms."""
    cfg = config or VADConfig()
    labels = classify_frames(samples, sample_rate=sample_rate, config=cfg)
    silence_frames_needed = max(1, cfg.silence_timeout_ms // cfg.frame_ms)

    segments: List[EndpointSegment] = []
    in_speech = False
    consecutive_speech = 0
    consecutive_silence = 0
    seg_start_frame = 0
    last_speech_frame = 0

    for i, is_speech in enumerate(labels):
        if not in_speech:
            if is_speech:
                consecutive_speech += 1
                if consecutive_speech == 1:
                    seg_start_frame = i
                if consecutive_speech >= cfg.min_speech_frames:
                    in_speech = True
                    last_speech_frame = i
                    consecutive_silence = 0
            else:
                consecutive_speech = 0
        else:
            if is_speech:
                last_speech_frame = i
                consecutive_silence = 0
            else:
                consecutive_silence += 1
                if consecutive_silence >= silence_frames_needed:
                    segments.append(
                        EndpointSegment(
                            start_ms=seg_start_frame * cfg.frame_ms,
                            speech_end_ms=(last_speech_frame + 1) * cfg.frame_ms,
                            endpoint_emitted_ms=(i + 1) * cfg.frame_ms,
                        )
                    )
                    in_speech = False
                    consecutive_speech = 0
                    consecutive_silence = 0

    if in_speech:
        segments.append(
            EndpointSegment(
                start_ms=seg_start_frame * cfg.frame_ms,
                speech_end_ms=(last_speech_frame + 1) * cfg.frame_ms,
                endpoint_emitted_ms=len(labels) * cfg.frame_ms,
            )
        )

    return segments


@dataclass(frozen=True)
class VADReport:
    false_trigger_rate: float
    segment_count: int
    premature_cutoff_detected: bool
    endpoint_latency_ms: int
    passed: bool


def evaluate_vad_behavior(
    noise_samples: Sequence[int],
    hesitation_utterance_samples: Sequence[int],
    sample_rate: int = 16000,
    config: VADConfig | None = None,
    max_false_trigger_rate: float = 0.05,
    max_endpoint_latency_ms: int = 800,
) -> VADReport:
    """Validate VAD false-trigger rate, mid-sentence hesitation tolerance, and endpoint latency."""
    cfg = config or VADConfig()
    ftr = compute_false_trigger_rate(noise_samples, sample_rate=sample_rate, config=cfg)
    segments = detect_endpoints(hesitation_utterance_samples, sample_rate=sample_rate, config=cfg)

    premature_cutoff = len(segments) > 1
    latency = segments[0].endpoint_latency_ms if segments else -1
    passed = (
        ftr <= max_false_trigger_rate
        and len(segments) == 1
        and not premature_cutoff
        and 0 <= latency <= max_endpoint_latency_ms
    )
    return VADReport(
        false_trigger_rate=ftr,
        segment_count=len(segments),
        premature_cutoff_detected=premature_cutoff,
        endpoint_latency_ms=latency,
        passed=passed,
    )
