"""Shared offline-first Voice & Conversational Audio AI testing utilities."""

from .asr import (
    ASRResult,
    compute_cer,
    compute_wer,
    evaluate_asr_sample,
    extract_entities,
    levenshtein_distance,
    normalize_transcript,
)
from .audio import (
    DegradationReport,
    compute_rms,
    compute_snr_db,
    downsample_to_telephony_8khz,
    evaluate_degradation_curve,
    generate_speech_envelope_pcm,
    generate_white_noise_pcm,
    mix_pcm,
    read_wav_16bit,
    write_wav_16bit,
)
from .duplex import BargeInEvent, FullDuplexAgent, VoiceState
from .gate import run_all_pillars, write_gate_reports
from .latency import (
    LatencyReport,
    TurnLatency,
    WebRTCReport,
    evaluate_latency_slo,
    percentile,
    simulate_webrtc_transport,
)
from .safety import PIIScrubResult, SafetyDecision, evaluate_voice_safety, scrub_pii
from .vad import EndpointSegment, VADConfig, VADReport, classify_frames, compute_false_trigger_rate, detect_endpoints, evaluate_vad_behavior

__all__ = [
    "ASRResult",
    "compute_cer",
    "compute_wer",
    "evaluate_asr_sample",
    "extract_entities",
    "levenshtein_distance",
    "normalize_transcript",
    "DegradationReport",
    "compute_rms",
    "compute_snr_db",
    "downsample_to_telephony_8khz",
    "evaluate_degradation_curve",
    "generate_speech_envelope_pcm",
    "generate_white_noise_pcm",
    "mix_pcm",
    "read_wav_16bit",
    "write_wav_16bit",
    "BargeInEvent",
    "FullDuplexAgent",
    "VoiceState",
    "run_all_pillars",
    "write_gate_reports",
    "LatencyReport",
    "TurnLatency",
    "WebRTCReport",
    "evaluate_latency_slo",
    "percentile",
    "simulate_webrtc_transport",
    "PIIScrubResult",
    "SafetyDecision",
    "evaluate_voice_safety",
    "scrub_pii",
    "EndpointSegment",
    "VADConfig",
    "VADReport",
    "classify_frames",
    "compute_false_trigger_rate",
    "detect_endpoints",
    "evaluate_vad_behavior",
]
