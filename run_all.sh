#!/usr/bin/env bash
set -euo pipefail
for d in day-*; do
  echo "== $d"
  PYTHONPATH=. python3 -m unittest discover -s "$d"
done
echo "== Running Unified Voice AI CI Gate"
python3 day-7-voice-ci-gate/gate.py
