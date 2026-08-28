#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
PYTHON="$ROOT/.venv/bin/brainviz-preprocess"
XDF_FILES=("$ROOT"/data/sourcedata/sub-P*/ses-S*/eeg/*.xdf(N))

if [[ ! -x "$PYTHON" ]]; then
  print -u2 "분석 환경이 없습니다. 먼저 .venv/bin/python -m pip install -e '.[analysis,dev]'를 실행하세요."
  exit 1
fi

if (( ${#XDF_FILES[@]} == 0 )); then
  print -u2 "data/sourcedata에서 participant XDF를 찾지 못했습니다."
  exit 1
fi

cd "$ROOT"
"$PYTHON" \
  --config "$ROOT/config/analysis.toml" \
  --skip-existing \
  "$@" \
  "${XDF_FILES[@]}"
