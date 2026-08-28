#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OVERWRITE=()
if [[ "${1:-}" == "--overwrite" ]]; then
  OVERWRITE=(--overwrite)
fi

.venv/bin/brainviz-surprisal-score \
  --config config/surprisal.observed.toml \
  "${OVERWRITE[@]}"

.venv/bin/brainviz-surprisal-analysis \
  --config config/surprisal.observed.toml \
  "${OVERWRITE[@]}"
