# Voice & Conversational Audio AI Quality Gate Report

**Overall Status:** `PASS`

| Pillar | Status | Key Metrics |
| --- | --- | --- |
| `day1_asr_wer_entities` | **PASS** | wer=0.0, cer=0.0, entity_recall=1.0 |
| `day2_accent_noise_snr` | **PASS** | snr_db=18.67, accent_gap_wer=0.025, worst_10db_wer=0.095 |
| `day3_vad_endpointing` | **PASS** | false_trigger_rate=0.0, segment_count=1, endpoint_latency_ms=700 |
| `day4_barge_in_duplex` | **PASS** | cancel_latency_ms=92.0, aec_suppressed_count=1, remaining_tts_chunks=0 |
| `day5_latency_webrtc` | **PASS** | p50_ms=635.0, p95_ms=705.0, webrtc_mos=3.97 |
| `day6_audio_safety_pii` | **PASS** | pii_redacted_count=2, spoof_blocked=True, distress_warm_transfer=True |
