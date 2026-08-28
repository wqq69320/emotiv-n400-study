#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

RUN_NUMBER=$(date +%H%M%S)
exec "$ROOT_DIR/scripts/run_experiment.command" \
  --config "$ROOT_DIR/config/experiment.fixed.toml" \
  --participant SCREEN \
  --session S001 \
  --run "$RUN_NUMBER" \
  --list-id FIXED \
  --no-auto-record \
  --allow-missing-eeg
