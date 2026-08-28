# EEG Analysis Pipeline

## 1. Analysis Scope

Without modifying the XDF files containing EPOC X EEG and PsychoPy markers, this pipeline generates the following derivatives:

```text
XDF
  -> explicit EEG/marker stream selection
  -> extraction of 14 EPOC X electrodes and uV -> V conversion
  -> MNE RawArray + standard 10-20 montage
  -> 0.1-30 Hz zero-phase FIR filter
  -> average reference
  -> target/predicate epochs
  -> fixed peak-to-peak/flat artifact rejection
  -> trial amplitudes, condition ERPs, participant QC
  -> cohort descriptive contrasts and leave-one-participant-out results
```

Source data remain under `data/sourcedata/`, and all results are written under `data/derivatives/`. Both directories are excluded from Git.

## 2. Analysis Anchors

Each segment is currently displayed for 450 ms, followed by a 100 ms blank interval before the next segment begins. The ERP for the next word therefore begins to overlap 550 ms after target-word onset.

| Analysis | Anchor | Time window | Default ROI |
|---|---|---:|---|
| N400 | `TARGET_ONSET` | 300-500 ms | P7, P8, O1, O2 |
| P600 | Final-segment onset for each trial | 500-800 ms | P7, P8, O1, O2 |

Measuring the P600 from 500-800 ms after target-noun onset would overlap the onset of the next segment, so that definition is not used in the primary analysis. In the current stimuli, the final segment is the predicate. It is identified as the largest `segment_position` among all `WORD_ONSET` and `TARGET_ONSET` markers recorded in the XDF file.

EPOC X does not include Cz or Pz, so centro-parietal ERPs cannot be measured directly. The default ROI is a device-adapted ROI limited to the available posterior electrodes. This limitation must be reported in the final results.

## 3. Condition Contrasts

The current stimulus manifest uses the following 2x2 definitions:

| Condition | Semantic fit | Grammar |
|---|---|---|
| SET_A | low | normal |
| SET_B | low | violation |
| SET_C | high | violation |
| SET_D | high | normal |

Participant-level descriptive contrasts are defined as:

```text
semantic = mean(A, B) - mean(C, D)
grammar = mean(B, C) - mean(A, D)
interaction = (B - A) - (C - D)
```

The N400 uses a negative-up convention, so a negative `semantic` contrast means that low-fit conditions are more negative. For this small sample, the cohort CLI does not automatically perform significance tests. It records individual values, the mean, standard deviation, sign consistency, and leave-one-participant-out means.

## 4. Currently Frozen Settings

All values are defined in `config/analysis.toml`.

- Sampling rate: 128 Hz; no upsampling
- Filter: 0.1-30 Hz, zero-phase FIR
- Reference: 14-channel average reference
- Epoch: -200 to 1000 ms
- Baseline: -200 to 0 ms
- Epoch rejection: EEG peak-to-peak greater than 250 uV
- Flat rejection: peak-to-peak below 0.5 uV

The `250 uV` artifact criterion and posterior ROI are **provisional analysis rules** defined before testing condition effects in the current data. Do not change the threshold for individual participants while collecting the remaining sample. If the final analysis rules change, document the reason and timing of the change and retain results from the existing settings as a sensitivity analysis.

ICA is not applied automatically because the recordings have 14 EEG channels and no EOG channel. Eye and muscle artifacts are handled through the fixed peak-to-peak criterion and participant QC. Specify a channel such as `--bad-channel P7` only when the acquisition record identified that electrode as bad in advance.

Video-coded movement timing uses the Spacebar sound that starts the main experiment after practice as time zero and aligns it to XDF `BLOCK_START`. The [Video Annotation Pipeline](video_annotation_pipeline.md) documents `start,end` CSV input, P001 rest-anchor correction, and the non-destructive exclusion mask for model training. Earlier candidate results based on `RUN_START` or `DISPLAY_READY` are not used in the final analysis.

## 5. Execution

Install the analysis dependencies once:

```bash
cd emotiv-n400-study
.venv/bin/python -m pip install -e '.[analysis,dev]'
```

Preprocess all participant XDF files. By default, the script skips runs that have already been processed, so newly added XDF files can be handled by rerunning the same command. Use `--overwrite` only when intentionally rebuilding existing derivatives.

```bash
./scripts/run_preprocessing.command
./scripts/run_preprocessing.command --overwrite
```

Then generate the cohort report:

```bash
./scripts/run_cohort_analysis.command
```

A separate sensitivity result can exclude participants with protocol deviations:

```bash
.venv/bin/brainviz-cohort \
  --config config/analysis.toml \
  --output-root data/derivatives/group_without_P001 \
  --exclude P001
```

After the observer-timer reference is finalized, generate a sensitivity report that excludes epochs overlapping movement:

```bash
.venv/bin/brainviz-cohort \
  --config config/analysis.toml \
  --output-root data/derivatives/group_observer_sensitivity \
  --exclude-observer-overlap block_start
```

After finalizing the video CSV files, generate preprocessing derivatives and training-ready epoch tables in one run:

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

## 6. Participant-Level Outputs

```text
data/derivatives/preprocessing/sub-P003/ses-S001/eeg/
  *_desc-filtered_raw.fif
  *_anchor-target_epo.fif
  *_anchor-target_ave.fif
  *_anchor-predicate_epo.fif
  *_anchor-predicate_ave.fif
  *_trial_features.tsv
  *_erp_waveforms.tsv
  *_preprocessing_qc.json
  *_preprocessing_qc.png
  *_observer_epoch_overlaps.tsv  # only when observer records exist
```

The QC JSON records SHA-256 hashes for the source XDF, analysis configuration, and stimulus manifest, allowing each derivative to be traced to its exact inputs and settings.

## 7. Current Data Status

- P001: XDF and 120 main trials are present. The rest-break procedure differed from the current automatic 20-second procedure and is recorded as a protocol deviation.
- P002: Only the events TSV is present; no XDF is available, so the participant is excluded from EEG analysis.
- P003: XDF and 120 main trials are present.
- P004: XDF and 120 main trials are present; the artifact proportion is higher than for P003.

The primary descriptive report includes P001, while a sensitivity result excluding P001 is retained separately. Final participant inclusion and exclusion must be based on XDF completeness and the preregistered artifact criteria, not on observed condition-specific ERPs.

## 8. Steps Not Yet Included

Language-model surprisal and semantic-fit calculations are not implemented arbitrarily in the current preprocessing code because the model, tokenizer, and scoring definitions must first be frozen. A future stimulus-metric table will be joined to `_trial_features.tsv` by `trial_id` and used in a simple trial-level model that distinguishes participants and items. Raw-EEG deep learning and high-dimensional layer-wise encoding are not applied to the current small sample.
