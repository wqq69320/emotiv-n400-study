#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FIGURE_DIR="$ROOT_DIR/docs/figures"
SOURCE="$FIGURE_DIR/research_pipeline.tex"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/brainviz-pipeline.XXXXXX")"
PDF_BUILD_DIR="$BUILD_DIR/pdf"
PDFTOCAIRO="$(command -v pdftocairo || true)"

cleanup() {
  rm -rf "$BUILD_DIR"
}
trap cleanup EXIT

for tool in latexmk gs; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    print -u2 "Required rendering tool not found: $tool"
    exit 1
  fi
done

if [[ -z "$PDFTOCAIRO" ]]; then
  print -u2 "Required rendering tool not found: pdftocairo (Poppler)"
  exit 1
fi

mkdir -p "$PDF_BUILD_DIR"

latexmk \
  -pdf \
  -interaction=nonstopmode \
  -halt-on-error \
  -outdir="$PDF_BUILD_DIR" \
  "$SOURCE"

cp "$PDF_BUILD_DIR/research_pipeline.pdf" "$FIGURE_DIR/research_pipeline.pdf"

"$PDFTOCAIRO" \
  -svg \
  "$FIGURE_DIR/research_pipeline.pdf" \
  "$FIGURE_DIR/research_pipeline.svg"

gs \
  -dSAFER \
  -dBATCH \
  -dNOPAUSE \
  -dUseCropBox \
  -sDEVICE=pngalpha \
  -r360 \
  -dTextAlphaBits=4 \
  -dGraphicsAlphaBits=4 \
  -sOutputFile="$FIGURE_DIR/research_pipeline.png" \
  "$FIGURE_DIR/research_pipeline.pdf"

print "Rendered research pipeline:"
print "  $FIGURE_DIR/research_pipeline.pdf"
print "  $FIGURE_DIR/research_pipeline.svg"
print "  $FIGURE_DIR/research_pipeline.png"
