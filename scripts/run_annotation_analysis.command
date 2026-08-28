#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
PYTHON="$ROOT/.venv/bin/python"

if (( $# < 4 )); then
  print -u2 "사용법: ./scripts/run_annotation_analysis.command <analysis-id> <annotation-version> <P001.csv> [P002.csv ...]"
  exit 2
fi

ANALYSIS_ID="$1"
ANNOTATION_VERSION="$2"
shift 2

cd "$ROOT"
"$PYTHON" -m brainviz_study.video_annotation_import \
  --config "$ROOT/config/analysis.toml" \
  --version "$ANNOTATION_VERSION" \
  "$@"

"$ROOT/scripts/run_model_ready_pipeline.command" "$ANALYSIS_ID" "$ANNOTATION_VERSION"

"$PYTHON" -m brainviz_study.cohort \
  --config "$ROOT/config/analysis.toml" \
  --model-ready-tsv "$ROOT/data/derivatives/model-ready/$ANALYSIS_ID/all_epochs_with_qc.tsv" \
  --output-root "$ROOT/data/derivatives/group_$ANALYSIS_ID"
