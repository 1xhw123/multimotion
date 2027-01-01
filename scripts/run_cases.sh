#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
# Uncomment below if running in an offline environment with local checkpoints
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

CASE="${1:-all}"
BACKBONE="${2:-wan22_i2v}"   # wan22_i2v | cogvideox_i2v | wan22_t2v

python3 -u scripts/run_cases.py --backbone "$BACKBONE" --case "$CASE" --eval
