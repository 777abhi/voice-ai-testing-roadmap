# Voice & Conversational Audio AI Agents Testing (7-Day Offline-First Lab)

An offline-first, zero-dependency Python 3 (`unittest` + `wave` + `struct`) quality engineering laboratory for testing enterprise contact-center and consumer voice AI agents across acoustic, conversational, latency, and safety boundaries.

## Why This Lab Exists

Text-only LLM evaluations miss the real-world failure modes that break production voice agents:
- Low overall Word Error Rate (WER) masking catastrophic alphanumeric policy/reference code or currency errors.
- Accent disparity and 8kHz PSTN narrowband audio degradation under noisy caller environments.
- Aggressive Voice Activity Detection (VAD) cutting off callers during natural 600ms mid-sentence hesitations.
- Agent self-interruption from uncancelled TTS acoustic echo or slow (>150ms) barge-in cancellation leaving stale audio buffers.
- Mouth-to-ear latency waterfall spikes (`VAD + ASR + LLM TTFT + TTS TTFB + WebRTC`) breaching the 800ms p95 conversational budget.
- Spoken payment cards, DOB, and SSNs leaking into logs, voice-jailbreak attacks, synthetic-voice spoofing, and distressed callers not receiving mandatory warm transfers.

## 7-Day Curriculum

| Day | Directory | Focus Area |
| --- | --- | --- |
| **Day 1** | `day-1-asr-wer-entities/` | Levenshtein WER & CER with transcript normalization + domain-critical entity/slot recall |
| **Day 2** | `day-2-accent-noise-snr/` | 16-bit PCM speech/noise WAV synthesis, SNR (dB), 8kHz telephony downsampling & accent degradation curves |
| **Day 3** | `day-3-vad-endpointing/` | Energy-based VAD frame classification, false-trigger rate, 600ms hesitation tolerance & endpointing latency |
| **Day 4** | `day-4-barge-in-duplex/` | Full-duplex voice state machine, <150ms barge-in TTS cancellation SLO, AEC echo guard & zero ghost buffers |
| **Day 5** | `day-5-latency-webrtc-jitter/` | End-to-end mouth-to-ear latency waterfall, p50/p95 (<800ms) SLOs & WebRTC packet-loss/jitter simulator |
| **Day 6** | `day-6-audio-safety-pii/` | Real-time transcript PII scrubber (formatted + spoken), voice-jailbreak & spoof gate, mandatory warm transfer |
| **Day 7** | `day-7-voice-ci-gate/` | Unified Voice AI Quality CI/CD Release Gate (`voice-gate-report.json` + `voice-gate-report.md`) |

## Quick Start

Requires Python 3.10+ (no `pip install` needed).

```bash
chmod +x run_all.sh
./run_all.sh
```

Run an individual day:

```bash
npm run test:day1
npm run test:day2
npm run test:day3
npm run test:day4
npm run test:day5
npm run test:day6
npm run test:day7
```

Test non-zero CI gate failure blocking with fault injection:

```bash
python3 day-7-voice-ci-gate/gate.py --inject-failure day4_duplex
```
