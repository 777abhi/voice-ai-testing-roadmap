#!/usr/bin/env python3
"""Day 7 CLI: Unified Voice & Conversational Audio AI CI/CD Release Gate."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicelab.gate import run_all_pillars, write_gate_reports  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Voice AI Quality CI/CD Release Gate")
    parser.add_argument("--out-dir", default=".", help="Directory for JSON and Markdown reports")
    parser.add_argument(
        "--inject-failure",
        default=None,
        choices=["day1_asr", "day2_noise", "day3_vad", "day4_duplex", "day5_latency", "day6_safety"],
        help="Optional fault injection to verify non-zero exit behavior",
    )
    args = parser.parse_args(argv)

    report = run_all_pillars(inject_failure=args.inject_failure)
    json_path, md_path = write_gate_reports(report, out_dir=args.out_dir)

    print(f"Voice AI CI Gate Status: {report['status']}")
    print(f"Reports written: {json_path}, {md_path}")
    if report["blocking_pillars"]:
        print(f"Blocking pillars: {', '.join(report['blocking_pillars'])}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
