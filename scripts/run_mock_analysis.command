#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${SCRIPT_DIR:h}"
PYTHON="${REPO_ROOT}/.venv/bin/python"
CONFIG="${REPO_ROOT}/config/analysis.mock.toml"
MOCK_ROOT="${REPO_ROOT}/data/mock"

cd "${REPO_ROOT}"

"${PYTHON}" -m brainviz_study.mock_xdf --overwrite

xdf_files=(
  "${MOCK_ROOT}/sourcedata/sub-P002/ses-S001/eeg/sub-P002_ses-S001_task-sentence_run-001_eeg.xdf"
  "${MOCK_ROOT}/sourcedata/sub-P005/ses-S001/eeg/sub-P005_ses-S001_task-sentence_run-001_eeg.xdf"
  "${MOCK_ROOT}/sourcedata/sub-P006/ses-S001/eeg/sub-P006_ses-S001_task-sentence_run-001_eeg.xdf"
)

"${PYTHON}" -m brainviz_study.preprocessing \
  "${xdf_files[@]}" \
  --config "${CONFIG}" \
  --overwrite

"${PYTHON}" -m brainviz_study.results_report \
  --config "${CONFIG}" \
  --output-root "${MOCK_ROOT}/derivatives/results" \
  --data-kind synthetic_mock \
  --overwrite

print ""
print "Mock analysis complete."
print "Slide assets: ${MOCK_ROOT}/derivatives/results/slide_asset_manifest.json"
print "Metrics: ${MOCK_ROOT}/derivatives/results/metrics_summary.json"
