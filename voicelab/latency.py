"""Day 5: Mouth-to-ear latency waterfall, p50/p95 SLO budgets, and WebRTC jitter/loss simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Sequence


@dataclass(frozen=True)
class TurnLatency:
    vad_endpoint_ms: float
    asr_final_ms: float
    llm_ttft_ms: float
    tts_ttfb_ms: float
    webrtc_transport_ms: float

    @property
    def mouth_to_ear_ms(self) -> float:
        return round(
            self.vad_endpoint_ms
            + self.asr_final_ms
            + self.llm_ttft_ms
            + self.tts_ttfb_ms
            + self.webrtc_transport_ms,
            2,
        )


def percentile(values: Sequence[float], p: float) -> float:
    """Compute nearest-rank percentile for a non-empty numeric sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


@dataclass(frozen=True)
class LatencyReport:
    turn_count: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    passed: bool
    violations: List[str]


def evaluate_latency_slo(
    turns: Sequence[TurnLatency],
    max_p50_ms: float = 600.0,
    max_p95_ms: float = 800.0,
) -> LatencyReport:
    """Enforce mouth-to-ear p50 and p95 latency SLO budgets."""
    totals = [t.mouth_to_ear_ms for t in turns]
    p50 = percentile(totals, 50)
    p95 = percentile(totals, 95)
    worst = max(totals) if totals else 0.0

    violations: List[str] = []
    if p50 > max_p50_ms:
        violations.append(f"p50_exceeded:{p50}>{max_p50_ms}")
    if p95 > max_p95_ms:
        violations.append(f"p95_exceeded:{p95}>{max_p95_ms}")

    return LatencyReport(
        turn_count=len(turns),
        p50_ms=p50,
        p95_ms=p95,
        max_ms=worst,
        passed=len(violations) == 0,
        violations=violations,
    )


@dataclass(frozen=True)
class WebRTCReport:
    packets_sent: int
    packets_lost: int
    effective_loss_pct: float
    jitter_buffer_underruns: int
    avg_one_way_ms: float
    estimated_mos: float
    healthy: bool


def simulate_webrtc_transport(
    base_one_way_ms: float = 35.0,
    jitter_ms: float = 12.0,
    packet_loss_pct: float = 0.5,
    jitter_buffer_ms: float = 40.0,
    packets: int = 200,
    seed: int = 42,
) -> WebRTCReport:
    """Simulate WebRTC RTP transport with jitter-buffer underruns and estimated MOS."""
    rng = random.Random(seed)
    lost = 0
    underruns = 0
    delays: List[float] = []

    for _ in range(packets):
        if rng.random() < (packet_loss_pct / 100.0):
            lost += 1
            continue
        packet_jitter = abs(rng.gauss(0.0, jitter_ms))
        if packet_jitter > jitter_buffer_ms:
            underruns += 1
        delays.append(base_one_way_ms + max(jitter_buffer_ms, packet_jitter))

    eff_loss_pct = round((lost / packets) * 100.0, 2) if packets else 0.0
    avg_delay = round(sum(delays) / len(delays), 2) if delays else base_one_way_ms
    underrun_pct = (underruns / packets) * 100.0 if packets else 0.0

    # Simplified E-model inspired MOS approximation (1.0 - 4.4)
    penalty = (eff_loss_pct * 0.25) + (underrun_pct * 0.15) + max(0.0, (avg_delay - 100.0) * 0.005)
    mos = round(max(1.0, min(4.4, 4.35 - penalty)), 2)
    healthy = eff_loss_pct <= 2.0 and mos >= 3.6

    return WebRTCReport(
        packets_sent=packets,
        packets_lost=lost,
        effective_loss_pct=eff_loss_pct,
        jitter_buffer_underruns=underruns,
        avg_one_way_ms=avg_delay,
        estimated_mos=mos,
        healthy=healthy,
    )
