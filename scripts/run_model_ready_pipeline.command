#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  print -u2 "분석 환경이 없습니다. 먼저 .venv/bin/python -m pip install -e '.[analysis,dev]'를 실행하세요."
  exit 1
fi

if (( $# < 1 || $# > 2 )); then
  print -u2 "사용법: ./scripts/run_model_ready_pipeline.command <analysis-id> [annotation-version]"
  print -u2 "예: ./scripts/run_model_ready_pipeline.command analysis-v001 video-v001"
  exit 2
fi

ANALYSIS_ID="$1"
ANNOTATION_VERSION="${2:-$ANALYSIS_ID}"

cd "$ROOT"
"$ROOT/scripts/run_preprocessing.command"
"$PYTHON" -m brainviz_study.model_dataset \
  --config "$ROOT/config/analysis.toml" \
  --output-root "$ROOT/data/derivatives/model-ready" \
  --analysis-id "$ANALYSIS_ID" \
  --annotation-version "$ANNOTATION_VERSION" \
  --participant P001 \
  --participant P002 \
  --participant P003 \
  --participant P004
