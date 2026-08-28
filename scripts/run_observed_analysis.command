#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
PYTHON="$ROOT/.venv/bin/python"
PREPROCESS="$ROOT/.venv/bin/brainviz-preprocess"

if [[ ! -x "$PREPROCESS" ]]; then
  print -u2 "분석 환경이 없습니다. .venv/bin/python -m pip install -e '.[analysis,dev]'를 실행하세요."
  exit 1
fi

ANALYSIS_ID="${1:-observed-v001}"
ANNOTATION_VERSION="${2:-video-v001}"
CONFIG="$ROOT/config/analysis.observed.toml"
RECOVERED=("$ROOT"/data/recovered/sub-P00{2,5,6}/ses-S001/eeg/*.xdf(N))
NATIVE=("$ROOT"/data/sourcedata/sub-P00{1,3,4}/ses-S001/eeg/*.xdf(N))

if (( ${#RECOVERED[@]} != 3 )); then
  print -u2 "P002/P005/P006 복구 XDF 3개가 필요합니다: data/recovered/"
  exit 1
fi

cd "$ROOT"
"$PREPROCESS" --config "$CONFIG" --skip-existing "${NATIVE[@]}" "${RECOVERED[@]}"

MODEL_ARGS=()
for participant in P001 P002 P003 P004 P005 P006; do
  MODEL_ARGS+=(--participant "$participant")
done
"$PYTHON" -m brainviz_study.model_dataset \
  --config "$CONFIG" \
  --output-root "$ROOT/data/derivatives/model-ready-observed" \
  --analysis-id "$ANALYSIS_ID" \
  --annotation-version "$ANNOTATION_VERSION" \
  "${MODEL_ARGS[@]}"

"$ROOT/.venv/bin/brainviz-cohort" \
  --config "$CONFIG" \
  --model-ready-tsv \
    "$ROOT/data/derivatives/model-ready-observed/$ANALYSIS_ID/all_epochs_with_qc.tsv" \
  --output-root "$ROOT/data/derivatives/group-observed/$ANALYSIS_ID"

"$ROOT/.venv/bin/brainviz-results-report" \
  --config "$CONFIG" \
  --output-root "$ROOT/data/derivatives/results-observed/$ANALYSIS_ID" \
  --data-kind observed \
  --model-ready-tsv \
    "$ROOT/data/derivatives/model-ready-observed/$ANALYSIS_ID/all_epochs_with_qc.tsv"

"$ROOT/.venv/bin/brainviz-classifier-v2" \
  --config "$CONFIG" \
  --model-ready-tsv \
    "$ROOT/data/derivatives/model-ready-observed/$ANALYSIS_ID/all_epochs_with_qc.tsv" \
  --output-root "$ROOT/data/derivatives/results-observed/$ANALYSIS_ID" \
  --data-kind observed \
  --permutations 1000 \
  --pseudotrial-repeats 200

"$ROOT/.venv/bin/brainviz-observed-summary" \
  --project-root "$ROOT" \
  --analysis-id "$ANALYSIS_ID"

"$ROOT/.venv/bin/brainviz-final-package" \
  --project-root "$ROOT" \
  --analysis-id "$ANALYSIS_ID"
