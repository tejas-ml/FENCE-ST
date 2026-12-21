#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root; all model settings frozen before scoring.
python run.py benchmark --root "${1:?data root required}" --out "${2:-runs/v3}" --device "${3:-cuda:0}" --seeds 3156 0 1
