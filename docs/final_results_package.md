# Final Results Package

## Purpose

The original observed-data analysis outputs remain unchanged under `data/derivatives/results-observed/<analysis-id>/`. Presentations and result reviews use a separate final package that prevents V1/V2 confusion and preserves provenance.

```text
data/derivatives/final-observed/<analysis-id>/
  README.md
  RESULTS_KO.md
  FIGURE_CAPTIONS_KO.md
  PLOT_ONLY_INDEX_KO.md
  PRESENTATION_GUIDE_KO.md
  figures/
    main/
    supplementary/
    plots/
      core/
      supplementary/
      surprisal/
  tables/
    surprisal/
  machine-readable/
    surprisal/
  final_package_manifest.json
  SHA256SUMS.txt
```

## Evidence Hierarchy

1. The N400 semantic-fit ERP is the primary result.
2. The P600 grammaticality ERP is a secondary result.
3. Classifier V2 is a post-hoc exploratory analysis.
4. V1 classification is a baseline retained only as a supplementary figure.
5. Pseudo-trials are condition-level averaging results and must not be reported as single-trial performance.

`09_validation_summary` uses pre-V2 classification results. It remains in the original results directory but is excluded from the final package. The final summary uses `06_evidence_overview`.

`figures/plots/` stores standalone plots redrawn from source data, excluding slide backgrounds, explanatory cards, and composite panels. PNG files are rendered at 300 dpi for presentation use, while SVG files support resizing and text editing. `PLOT_ONLY_INDEX_KO.md` describes each file.

## Generation

The full observed-data pipeline creates the package automatically in its final stage:

```bash
./scripts/run_observed_analysis.command observed-v002 video-v001
```

Use the following command to package an existing analysis ID:

```bash
.venv/bin/brainviz-final-package \
  --project-root "$PWD" \
  --analysis-id observed-v001 \
  --surprisal-analysis-id surprisal-v001
```

`--surprisal-analysis-id` is optional. When provided, the command copies the separately versioned post-hoc surprisal results under `figures/plots/surprisal`, `tables/surprisal`, and `machine-readable/surprisal` without changing the existing ERP or classification namespace.

Use `--overwrite` only when rebuilding the same directory. This option replaces only directories containing a `brainviz.final_results_package.v1` manifest.

## Integrity Check

```bash
cd data/derivatives/final-observed/observed-v001
shasum -a 256 -c SHA256SUMS.txt
```

Every file must report `OK`. `final_package_manifest.json` records the SHA-256 hash, size, and analysis ID for each input and generated output.
