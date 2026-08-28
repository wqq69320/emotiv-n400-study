# Video Movement Annotation and Model-Input Pipeline

## 1. Time Reference

Video time `00:00:000` is the sound of the participant pressing the Spacebar to start the main experiment after practice. This moment corresponds to the experiment's `BLOCK_START` marker.

Do not trim the video or rewrite its timeline. Record times relative to the Spacebar sound in the CSV; the pipeline converts them to the XDF timeline of the source task events.

```text
xdf_time = BLOCK_START_xdf + aligned_video_time
```

## 2. Researcher Input Format

Review each participant's complete source video and record the start and end of every movement. Existing field notes are guides for locating intervals only; determine final timestamps by reviewing the video again.

```csv
start,end
00:17:000,00:18:250
00:28:000,00:40:000
```

- The header must be exactly `start,end`.
- Times use `MM:SS:MS`, where the final field is milliseconds. Three-digit notation is recommended.
- A point event can use the same value for start and end, but sustained movement must use its actual onset and offset.
- Even when no movement occurs, provide a header-only CSV to confirm that the complete video was reviewed. The pipeline stops if the file is missing.
- The timer continues through rest breaks. Every timestamp belongs to one continuous video timeline.

Preserve source annotations by analysis version:

```text
data/sourcedata/sub-P004/ses-S001/beh/video_annotations/video-v001/
  sub-P004_ses-S001_task-sentence_run-001_movement.csv
```

If corrections are required, create `video-v002/` instead of modifying the existing file. The template is available at `templates/video_annotations/movement.csv`.

## 3. P001 Rest Correction

For P001, record every rest-break start and end in a separate CSV on the same video timeline:

```text
data/sourcedata/sub-P001/ses-S001/beh/video_annotations/video-v001/
  sub-P001_ses-S001_task-sentence_run-001_movement.csv
  sub-P001_ses-S001_task-sentence_run-001_rest.csv
```

The rest CSV also uses the `start,end` format. The pipeline pairs video rest boundaries with XDF `REST_START` and `REST_END` markers in order and applies piecewise time correction. It uses piecewise alignment only when the count and order of rest intervals match in both sources. The rest CSV is an intermediate synchronization reference between the video and XDF timelines, not an instruction to delete EEG.

If a combined CSV records only some rest intervals, the pipeline does not guess which XDF breaks they represent. It quarantines every rest row in the import report and aligns movement using only the single `BLOCK_START` reference. Before the final analysis, create a new annotation version that fills in the missing rest intervals from the video.

The same correction can be applied to P003/P004 if their rest boundaries are coded. Without a rest CSV, the pipeline uses single-offset alignment from the Spacebar/`BLOCK_START` reference.

## 4. Movement-Handling Rules

The pipeline does not modify source XDF files, preprocessed FIF files, or existing trial features. It creates a new derivative table with the following columns for each ERP epoch:

```text
automatic_qc_retained
movement_overlap
movement_source_rows
rest_overlap
model_eligible
model_exclusion_reason
```

Movement intervals receive the before/after padding and alignment uncertainty defined in `config/analysis.toml`. If an epoch overlaps any part of the resulting interval, `movement_overlap=True`.

```text
model_eligible = passes automatic QC
                 AND does not overlap a movement interval
                 AND does not overlap a rest interval
```

The pipeline neither interpolates EEG values nor deletes movement rows from the source. It outputs both a complete audit table and the actual training table, allowing researchers to inspect exclusion reasons and retained trial counts by condition.

## 5. Execution

When the researcher provides a combined CSV with movement start/end in columns 1 and 2 and rest start/end in columns 3 and 4, use the following single command. The source input is copied unchanged into the analysis-version directory, and the command generates validated movement/rest CSV files plus a separate import report.

```bash
./scripts/run_annotation_analysis.command analysis-v001 video-v001 \
  ~/Downloads/P001.csv ~/Downloads/P002.csv \
  ~/Downloads/P003.csv ~/Downloads/P004.csv
```

Rows whose end precedes their start or whose interval falls outside the main experiment are not guessed or corrected; they are quarantined in `*_annotation_import.json`. A `MM:SS` value is treated as having omitted milliseconds and is completed only as `MM:SS:000`. As under the existing rule, a one- to three-digit final field is interpreted literally as milliseconds.

The command imports annotations, preprocesses EEG, creates movement-excluded training tables, and generates movement-excluded cohort descriptive results in sequence.

To analyze already placed separate CSV files, use the command below. The first argument is the new analysis-result ID, and the second is the video-annotation version.

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

The command preprocesses only new XDF files, validates P001-P004 annotations, and creates:

```text
data/derivatives/model-ready/analysis-v001/
  all_epochs_with_qc.tsv
  model_ready_epochs.tsv
  aligned_video_intervals.tsv
  participant_retention.tsv
  manifest.json
```

If the `analysis-v001` directory already exists, the command fails rather than overwriting it. Use a new analysis ID to rerun the same inputs. `manifest.json` records input paths and SHA-256 hashes, the alignment anchor, exclusion counts, and participants with missing EEG.

P002 currently has task events but no XDF or preprocessing features, so the pipeline reports `missing EEG` and omits the participant from the training table. Video annotations cannot substitute for EEG before a P002 XDF is obtained.

## 6. Model-Use Rules

`model_ready_epochs.tsv` can be read directly as model input, but participant, trial, and condition identifiers must remain attached. Subsequent train/test partitions must be made at the participant level so trials from the same participant never appear on both sides. Results based only on the currently available P001/P003/P004 data are exploratory and do not justify raw-EEG deep learning.
