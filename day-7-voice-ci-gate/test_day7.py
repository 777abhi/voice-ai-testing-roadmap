"""Day 7 Unit Tests: Unified Voice AI CI/CD Release Gate."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from voicelab.gate import run_all_pillars, write_gate_reports

ROOT = Path(__file__).resolve().parent.parent
GATE_SCRIPT = ROOT / "day-7-voice-ci-gate" / "gate.py"


class TestDay7VoiceCiGate(unittest.TestCase):
    def test_all_six_pillars_pass_and_write_reports(self) -> None:
        report = run_all_pillars()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["blocking_pillars"], [])
        self.assertEqual(len(report["pillars"]), 6)

        with tempfile.TemporaryDirectory() as tmp:
            json_path, md_path = write_gate_reports(report, out_dir=tmp)
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["status"], "PASS")
            self.assertIn("Voice & Conversational Audio AI Quality Gate Report", md_path.read_text(encoding="utf-8"))

    def test_cli_exits_zero_on_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(GATE_SCRIPT), "--out-dir", tmp],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("PASS", proc.stdout)

    def test_cli_exits_nonzero_on_injected_pillar_breach(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(GATE_SCRIPT), "--out-dir", tmp, "--inject-failure", "day4_duplex"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("FAIL", proc.stdout)
            report = json.loads((Path(tmp) / "voice-gate-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "FAIL")
            self.assertIn("day4_barge_in_duplex", report["blocking_pillars"])


if __name__ == "__main__":
    unittest.main()
