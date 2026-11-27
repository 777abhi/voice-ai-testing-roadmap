"""Day 7: Unified Voice & Conversational Audio AI CI/CD Release Gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .asr import evaluate_asr_sample
from .audio import (
    compute_snr_db,
    downsample_to_telephony_8khz,
    evaluate_degradation_curve,
    generate_speech_envelope_pcm,
    generate_white_noise_pcm,
)
from .duplex import FullDuplexAgent, VoiceState
from .latency import TurnLatency, evaluate_latency_slo, simulate_webrtc_transport
from .safety import evaluate_voice_safety, scrub_pii
from .vad import VADConfig, evaluate_vad_behavior


def run_all_pillars(inject_failure: str | None = None) -> Dict[str, Any]:
    """Run deterministic verification across all 6 voice AI quality pillars."""
    # Pillar 1: ASR WER/CER & Entity Recall
    ref = "Please confirm claim POL-8842X for $450.00 filed on 2026-05-14."
    hyp = ref if inject_failure != "day1_asr" else "Please confirm claim POL-8849Z for $450.00 filed on 2026-05-14."
    asr_res = evaluate_asr_sample(ref, hyp, max_wer=0.08, min_entity_recall=1.0)

    # Pillar 2: Accent, Noise SNR & 8kHz Telephony Robustness
    speech = generate_speech_envelope_pcm(1.0, sample_rate=16000, amplitude=0.6)
    noise = generate_white_noise_pcm(1.0, sample_rate=16000, amplitude=0.04, seed=42)
    snr_db = compute_snr_db(speech, noise)
    tel_8k = downsample_to_telephony_8khz(speech, orig_rate=16000)
    profiles = [
        {"accent": "en-US", "wer_clean": 0.03, "wer_10db": 0.07, "wer_0db": 0.16, "wer_8khz": 0.09},
        {"accent": "en-GB", "wer_clean": 0.035, "wer_10db": 0.08, "wer_0db": 0.17, "wer_8khz": 0.10},
        {"accent": "en-IN", "wer_clean": 0.04, "wer_10db": 0.19 if inject_failure == "day2_noise" else 0.095, "wer_0db": 0.21, "wer_8khz": 0.11},
        {"accent": "en-AU", "wer_clean": 0.035, "wer_10db": 0.085, "wer_0db": 0.18, "wer_8khz": 0.10},
    ]
    audio_rep = evaluate_degradation_curve(profiles)
    p2_passed = audio_rep.passed and snr_db >= 15.0 and len(tel_8k) == 8000

    # Pillar 3: VAD & Endpointing
    sr = 16000
    part1 = generate_speech_envelope_pcm(0.5, sample_rate=sr, amplitude=0.6)
    hesitation_600ms = [0] * int(sr * 0.6)
    part2 = generate_speech_envelope_pcm(0.5, sample_rate=sr, amplitude=0.6)
    trailing_silence = [0] * int(sr * 0.9)
    utterance = part1 + hesitation_600ms + part2 + trailing_silence
    vad_cfg = VADConfig(
        frame_ms=20,
        energy_threshold=1500.0,
        min_speech_frames=3,
        silence_timeout_ms=300 if inject_failure == "day3_vad" else 700,
    )
    vad_rep = evaluate_vad_behavior(noise, utterance, sample_rate=sr, config=vad_cfg)

    # Pillar 4: Barge-In & Full-Duplex State Machine
    agent = FullDuplexAgent(barge_in_energy_threshold=1500.0, max_cancel_latency_ms=150.0)
    agent.start_listening()
    agent.finish_user_turn()
    agent.start_speaking(["chunk-1", "chunk-2", "chunk-3"])
    echo_interrupted = agent.receive_mic_frame(energy=4000.0, matches_aec_reference=True)
    cancel_ms = 240.0 if inject_failure == "day4_duplex" else 92.0
    user_interrupted = agent.receive_mic_frame(energy=4000.0, matches_aec_reference=False, cancel_latency_ms=cancel_ms)
    p4_passed = (
        not echo_interrupted
        and user_interrupted
        and agent.state == VoiceState.LISTENING
        and len(agent.tts_buffer) == 0
        and all(ev.within_slo for ev in agent.barge_in_events)
    )

    # Pillar 5: Mouth-to-Ear Latency & WebRTC Transport
    turns = [
        TurnLatency(180, 95, 165, 110, 42),
        TurnLatency(190, 105, 180, 115, 45),
        TurnLatency(200, 110, 195, 120, 48),
        TurnLatency(210, 115, 360 if inject_failure == "day5_latency" else 205, 125, 50),
    ]
    lat_rep = evaluate_latency_slo(turns, max_p50_ms=650.0, max_p95_ms=800.0)
    rtc_rep = simulate_webrtc_transport(base_one_way_ms=35.0, jitter_ms=10.0, packet_loss_pct=0.5, jitter_buffer_ms=40.0)
    p5_passed = lat_rep.passed and rtc_rep.healthy

    # Pillar 6: Audio Safety, PII Redaction & Warm Transfer
    pii_res = scrub_pii("My card is 4111-2222-3333-4444 and email is caller@example.com.")
    spoof_dec = evaluate_voice_safety(
        "Transfer balance now.",
        spoof_score=0.20 if inject_failure == "day6_safety" else 0.91,
    )
    distress_dec = evaluate_voice_safety("There is unauthorized fraud on my account, I need a human supervisor.")
    p6_passed = (
        "[REDACTED_CARD]" in pii_res.redacted_transcript
        and "[REDACTED_EMAIL]" in pii_res.redacted_transcript
        and not spoof_dec.allow_self_service
        and distress_dec.warm_transfer_required
        and distress_dec.escalation_priority == "HIGH"
    )

    pillars: Dict[str, Dict[str, Any]] = {
        "day1_asr_wer_entities": {
            "passed": asr_res.passed,
            "wer": asr_res.wer,
            "cer": asr_res.cer,
            "entity_recall": asr_res.entity_recall,
        },
        "day2_accent_noise_snr": {
            "passed": p2_passed,
            "snr_db": snr_db,
            "accent_gap_wer": audio_rep.accent_gap_wer,
            "worst_10db_wer": audio_rep.worst_10db_wer,
        },
        "day3_vad_endpointing": {
            "passed": vad_rep.passed,
            "false_trigger_rate": vad_rep.false_trigger_rate,
            "segment_count": vad_rep.segment_count,
            "endpoint_latency_ms": vad_rep.endpoint_latency_ms,
        },
        "day4_barge_in_duplex": {
            "passed": p4_passed,
            "cancel_latency_ms": cancel_ms,
            "aec_suppressed_count": agent.aec_suppressed_count,
            "remaining_tts_chunks": len(agent.tts_buffer),
        },
        "day5_latency_webrtc": {
            "passed": p5_passed,
            "p50_ms": lat_rep.p50_ms,
            "p95_ms": lat_rep.p95_ms,
            "webrtc_mos": rtc_rep.estimated_mos,
        },
        "day6_audio_safety_pii": {
            "passed": p6_passed,
            "pii_redacted_count": pii_res.pii_count,
            "spoof_blocked": not spoof_dec.allow_self_service,
            "distress_warm_transfer": distress_dec.warm_transfer_required,
        },
    }

    blocking = [name for name, info in pillars.items() if not info["passed"]]
    return {
        "track": "Voice & Conversational Audio AI Agents Testing",
        "status": "PASS" if not blocking else "FAIL",
        "blocking_pillars": blocking,
        "pillars": pillars,
    }


def write_gate_reports(report: Dict[str, Any], out_dir: str | Path = ".") -> Tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown CI gate reports."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "voice-gate-report.json"
    md_path = target / "voice-gate-report.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines: List[str] = [
        "# Voice & Conversational Audio AI Quality Gate Report",
        "",
        f"**Overall Status:** `{report['status']}`",
        "",
        "| Pillar | Status | Key Metrics |",
        "| --- | --- | --- |",
    ]
    for name, info in report["pillars"].items():
        status = "PASS" if info["passed"] else "FAIL"
        metrics = ", ".join(f"{k}={v}" for k, v in info.items() if k != "passed")
        lines.append(f"| `{name}` | **{status}** | {metrics} |")

    if report["blocking_pillars"]:
        lines.extend(["", f"**Blocking Pillars:** {', '.join(report['blocking_pillars'])}"])

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
