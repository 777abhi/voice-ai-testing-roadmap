"""Day 2: Synthetic 16-bit PCM audio generation, SNR calculation, 8kHz telephony simulation, and accent/noise degradation curves."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import struct
from typing import Dict, List, Sequence, Tuple
import wave

PCM_MIN = -32768
PCM_MAX = 32767


def _clamp_pcm(value: float) -> int:
    return max(PCM_MIN, min(PCM_MAX, int(round(value))))


def generate_speech_envelope_pcm(
    duration_sec: float,
    sample_rate: int = 16000,
    freq_hz: float = 220.0,
    amplitude: float = 0.6,
) -> List[int]:
    """Generate a deterministic speech-like amplitude-modulated 16-bit PCM waveform."""
    total_samples = int(round(duration_sec * sample_rate))
    peak = amplitude * PCM_MAX
    samples: List[int] = []
    for i in range(total_samples):
        t = i / sample_rate
        # Syllable-rate envelope (~4 Hz) over harmonic voice fundamental
        envelope = 0.5 + 0.5 * math.sin(2.0 * math.pi * 4.0 * t)
        carrier = (
            0.7 * math.sin(2.0 * math.pi * freq_hz * t)
            + 0.3 * math.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
        )
        samples.append(_clamp_pcm(peak * envelope * carrier))
    return samples


def generate_white_noise_pcm(
    duration_sec: float,
    sample_rate: int = 16000,
    amplitude: float = 0.05,
    seed: int = 42,
) -> List[int]:
    """Generate deterministic 16-bit PCM white noise."""
    rng = random.Random(seed)
    total_samples = int(round(duration_sec * sample_rate))
    peak = amplitude * PCM_MAX
    return [_clamp_pcm(rng.uniform(-peak, peak)) for _ in range(total_samples)]


def mix_pcm(signal: Sequence[int], noise: Sequence[int]) -> List[int]:
    """Mix signal and noise PCM buffers with 16-bit saturation clamping."""
    length = min(len(signal), len(noise))
    return [_clamp_pcm(signal[i] + noise[i]) for i in range(length)]


def write_wav_16bit(path: str, samples: Sequence[int], sample_rate: int = 16000) -> None:
    """Write mono 16-bit PCM samples to a standard WAV file using Python stdlib."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        packed = struct.pack(f"<{len(samples)}h", *samples)
        wf.writeframes(packed)


def read_wav_16bit(path: str) -> Tuple[int, List[int]]:
    """Read mono 16-bit PCM samples and sample rate from a WAV file."""
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        samples = list(struct.unpack(f"<{n_frames}h", raw))
    return sample_rate, samples


def compute_rms(samples: Sequence[int]) -> float:
    """Compute Root Mean Square (RMS) amplitude of PCM samples."""
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def compute_snr_db(signal: Sequence[int], noise: Sequence[int]) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in decibels (dB)."""
    sig_rms = compute_rms(signal)
    noise_rms = compute_rms(noise)
    if noise_rms == 0.0:
        return float("inf") if sig_rms > 0.0 else 0.0
    if sig_rms == 0.0:
        return float("-inf")
    return round(20.0 * math.log10(sig_rms / noise_rms), 2)


def downsample_to_telephony_8khz(samples: Sequence[int], orig_rate: int = 16000) -> List[int]:
    """Simulate 8kHz PSTN telephony narrowband by low-pass averaging and decimating."""
    if orig_rate <= 8000:
        return list(samples)
    factor = max(1, orig_rate // 8000)
    downsampled: List[int] = []
    for i in range(0, len(samples) - factor + 1, factor):
        chunk = samples[i : i + factor]
        downsampled.append(_clamp_pcm(sum(chunk) / len(chunk)))
    return downsampled


@dataclass(frozen=True)
class DegradationReport:
    accent_gap_wer: float
    worst_10db_wer: float
    worst_8khz_wer: float
    monotonic_noise_degradation: bool
    passed: bool
    violations: List[str]


def evaluate_degradation_curve(
    profiles: Sequence[Dict[str, object]],
    max_wer_at_10db: float = 0.12,
    max_wer_8khz: float = 0.14,
    max_accent_gap: float = 0.05,
) -> DegradationReport:
    """Evaluate WER degradation across SNR tiers, 8kHz telephony, and accent cohorts."""
    violations: List[str] = []
    clean_wers: List[float] = []
    snr10_wers: List[float] = []
    narrowband_wers: List[float] = []
    monotonic = True

    for p in profiles:
        accent = str(p["accent"])
        clean = float(p["wer_clean"])
        snr10 = float(p["wer_10db"])
        snr0 = float(p["wer_0db"])
        tel8k = float(p["wer_8khz"])

        clean_wers.append(clean)
        snr10_wers.append(snr10)
        narrowband_wers.append(tel8k)

        if not (clean <= snr10 <= snr0):
            monotonic = False
            violations.append(f"non_monotonic_curve:{accent}")
        if snr10 > max_wer_at_10db:
            violations.append(f"wer_10db_exceeded:{accent}={snr10:.3f}")
        if tel8k > max_wer_8khz:
            violations.append(f"wer_8khz_exceeded:{accent}={tel8k:.3f}")

    accent_gap = round(max(snr10_wers) - min(snr10_wers), 4) if snr10_wers else 0.0
    if accent_gap > max_accent_gap:
        violations.append(f"accent_disparity_exceeded:{accent_gap:.4f}>{max_accent_gap:.4f}")

    return DegradationReport(
        accent_gap_wer=accent_gap,
        worst_10db_wer=max(snr10_wers) if snr10_wers else 0.0,
        worst_8khz_wer=max(narrowband_wers) if narrowband_wers else 0.0,
        monotonic_noise_degradation=monotonic,
        passed=len(violations) == 0,
        violations=violations,
    )
