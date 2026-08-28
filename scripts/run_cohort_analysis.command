#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
COMMAND="$ROOT/.venv/bin/brainviz-cohort"

if [[ ! -x "$COMMAND" ]]; then
  print -u2 "분석 환경이 없습니다. 먼저 .venv/bin/python -m pip install -e '.[analysis,dev]'를 실행하세요."
  exit 1
fi

cd "$ROOT"
"$COMMAND" \
  --config "$ROOT/config/analysis.toml" \
  --output-root "$ROOT/data/derivatives/group" \
  "$@"
