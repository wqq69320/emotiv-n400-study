# Mock XDF and Results-Reporting Pipeline

## Purpose

These **synthetic test data** verify that the preprocessing, statistical, and visualization code runs end to end while EEG XDF files are unavailable for P002, P005, and P006. Mock XDF files are not recovered real EEG, substitutes for real EEG, or imputations of missing EEG.

```text
Marker timing from recorded PsychoPy events TSV files
  + fully synthetic 19-channel EPOC X-compatible signals
  -> data/mock/sourcedata/*.xdf
  -> frozen MNE preprocessing
  -> data/mock/derivatives/preprocessing
  -> statistics, QC, classification, and slide figures
  -> data/mock/derivatives/results
```

## Separation Rules

- Real source data: `data/sourcedata/`
- Real derivatives: `data/derivatives/`
- Mock XDF files and all mock outputs: `data/mock/`
- Every mock XDF header, manifest, and figure header is labeled `SYNTHETIC MOCK`.
- The generator and report commands refuse to run unless the path contains a directory named exactly `mock`.
- Mock participants must never be combined with real participants in tables, statistics, or models.
- Mock values and figures must not be used as research results in a paper or presentation. The current figures validate layouts and the analysis pipeline only.

Marker timing comes from each participant's recorded events TSV, but EEG values are generated with a fixed seed without copying, interpolating, or learning from any real EEG. The synthetic signals contain condition-specific N400/P600 patterns and condition-balanced artifacts so the pipeline can be tested for recovery of known effects and rejected trials.

## Execution

Install the analysis dependencies and run the dedicated command:

```bash
cd emotiv-n400-study
.venv/bin/python -m pip install -e '.[analysis,dev]'
./scripts/run_mock_analysis.command
```

The command performs the following steps in order:

1. Generate P002/P005/P006 mock XDF files and a generation manifest.
2. Preprocess each XDF with the same configuration used for real data.
3. Calculate participant-level descriptive statistics and effect sizes.
4. Evaluate split-half reliability and leave-one-participant-out classification.
5. Generate a classification null distribution with 250 within-participant label permutations.
6. Create 3200x1800 PNG and editable SVG slide assets.

## Primary Outputs

```text
data/mock/mock_xdf_manifest.json
data/mock/derivatives/results/
  metrics_summary.json
  slide_asset_manifest.json
  participant_condition_metrics.tsv
  participant_contrasts.tsv
  participant_qc_metrics.tsv
  participant_forest_intervals.tsv
  channel_baseline_noise.tsv
  classifier_fold_metrics.tsv
  01_pipeline_provenance_qc.png/.svg
  02_erp_n400.png/.svg
  03_erp_p600.png/.svg
  04_factorial_condition_effects.png/.svg
  05_participant_effect_forest.png/.svg
  06_effect_topographies.png/.svg
  07_spectral_quality_reliability.png/.svg
  08_classifier_validation.png/.svg
  09_validation_summary.png/.svg
```

## Statistical and Modeling Rules

- The unit of analysis for effects is the participant, not the trial.
- In addition to the mean and SD, record participant bootstrap CIs, t intervals, Cohen's `dz`, the small-sample Hedges correction, exact two-sided sign-flip `p`, sign consistency, and the leave-one-out range.
- Participant-level forest intervals resample trials within each condition.
- The classifier uses only the preregistered time-window features: `14 channels x 4 temporal bins`.
- Standardization and model fitting occur only within each fold's training participants, leaving one complete participant as evaluation data in every fold.
- High recovery rates and classification performance on mock data validate the code only; they do not support the research hypotheses.
