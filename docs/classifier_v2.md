# Classifier V2 Exploratory Pipeline

## Purpose

The V1 classifier used 56 features formed by dividing the preregistered time window into four bins across 14 channels, together with `LogisticRegression(C=0.5)`. V2 uses the same movement-QC epochs but compares lower-dimensional, ERP-hypothesis-aligned features under stronger regularization in separate outputs. It does not modify or overwrite V1 results.

V2 was designed after inspecting the `observed-v001` results, so every V2 analysis is **post-hoc exploratory**. Its performance must not be reported as confirmatory without an independent participant sample.

## Models

| Model | Features | New-participant calibration | C |
|---|---|---|---|
| `roi_mean_uncalibrated` | One mean across the preregistered ROI and full time window | None | Fixed at 0.001 |
| `roi_mean_batch_centered` | One ROI mean | Remove the unlabeled session mean | Fixed at 0.001 |
| `roi_time_bins_batch_zscore_nested` | ROI means in four time bins | Unlabeled session z-score | Inner LOSO |
| `all_channel_bins_batch_zscore_nested` | 14 channels x four time bins | Unlabeled session z-score | Inner LOSO |

The primary model is `roi_mean_uncalibrated`. The N400 uses `P7/P8/O1/O2` from 300-500 ms, and the P600 uses the same ROI from 500-800 ms. These definitions are read from `config/analysis.observed.toml`.

## Validation Contract

- Each outer evaluation fold holds out one participant in full (LOSO).
- For tunable models, `C` is selected through inner LOSO using only participants in the outer training set.
- The primary metric is macro participant balanced accuracy: the unweighted mean of participant-level balanced accuracy.
- The population-generalization test uses an exact sign-flip test on each participant's balanced-accuracy difference from 0.5.
- The item test jointly flips factorial pairs of the same item across all participants.
- A separate stress test simultaneously excludes one participant and one item fold from training.
- Reports explicitly retain the limitation that every participant saw the stimuli in the same order.

The pipeline does not create an evaluation that randomly mixes trials between training and test sets. Allowing EEG characteristics from the same participant into both partitions could inflate performance.

## Pseudo-Trials

For both the uncalibrated primary model and the batch-centered ROI model, the pipeline averages non-overlapping groups of either 5 or 10 trials from the same participant and class, then repeats LOSO evaluation. The batch-centered result applies only when the entire unlabeled session can be used for calibration. Each source trial is used at most once within a repetition but can be used again in another repetition. Repeated scores therefore do not represent independent observations or additional participants.

## Execution

V2 is included in the complete observed-data pipeline:

```bash
./scripts/run_observed_analysis.command observed-v002 video-v001
```

To add only V2 to an existing analysis ID, run:

```bash
.venv/bin/brainviz-classifier-v2 \
  --config config/analysis.observed.toml \
  --model-ready-tsv \
    data/derivatives/model-ready-observed/observed-v001/all_epochs_with_qc.tsv \
  --output-root data/derivatives/results-observed/observed-v001 \
  --data-kind observed \
  --permutations 1000 \
  --pseudotrial-repeats 200
```

## Outputs

- `classifier_v2_metrics.json`: complete rules, models, tests, and null distributions
- `classifier_v2_fold_metrics.tsv`: participant-level performance
- `classifier_v2_predictions.tsv`: trial-level out-of-fold predictions
- `classifier_v2_summary.md`: summary for presentation and review
- `classifier_v2_benchmark.png/.svg`: comparison of models, generalization tests, and pseudo-trials

Do not select only the best-performing candidate and promote it to the primary result. Preserve every candidate and participant fold together, and prioritize ERP and participant-level inference in the final research conclusions.
