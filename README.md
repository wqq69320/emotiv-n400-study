# BrainViz N400/P600 EEG Study

This repository supports an EMOTIV EEG study of how **lexical surprisal** and **semantic fit** affect N400/P600 responses during Korean sentence processing. It includes device profiles for Emotiv Insight 2.0 and EPOC X headsets.

## Scope

- PsychoPy RSVP stimulus presentation with flip-locked LSL markers
- A LabRecorder/XDF acquisition chain that records EmotivPRO EEG and event markers together
- XDF structure, channel, timestamp, and marker quality checks with limited framing recovery
- MNE-based EPOC X preprocessing, N400/P600 epoching, and fixed artifact criteria
- Model-ready trial generation that applies video-coded movement intervals without modifying source data
- Participant-level ERP inference, leave-one-subject-out (LOSO) classification, and frozen-language-model surprisal analysis
- Mock XDF data, automated tests, and versioned tables, figures, and manifests

## End-to-End Research Pipeline

<p align="center">
  <img src="docs/figures/research_pipeline.svg" alt="BrainViz EEG language-study end-to-end research pipeline" width="100%">
</p>

The same provenance chain connects stimulus design and EPOC X acquisition to XDF synchronization, video-based movement exclusion, ERP, classification, language-model surprisal analysis, participant-level inference, and version-locked outputs. Source XDF files and videos are never overwritten. The repository retains the [TikZ source](docs/figures/research_pipeline.tex), [PDF](docs/figures/research_pipeline.pdf), and [high-resolution PNG](docs/figures/research_pipeline.png). Rebuild all three formats with:

```bash
./scripts/build_research_pipeline.command
```

The shared analysis timeline is defined by the `time_stamps` stored for each XDF stream. The EMOTIV `Timestamp` in the first column of the EEG payload uses a separate epoch clock and must not be used to align streams directly.

Detailed rationale and fixed parameters are documented in [Acquisition and Time Alignment](docs/acquisition_pipeline.md), [EEG Analysis](docs/analysis_pipeline.md), [Video Annotation](docs/video_annotation_pipeline.md), [Classifier V2](docs/classifier_v2.md), and [Surprisal Analysis](docs/surprisal_analysis.md).

## Quick Start

1. Connect a supported EMOTIV headset, verify signal quality in EmotivPRO, and enable the EEG LSL outlet.
2. Open LabRecorder with the study configuration.

```bash
./scripts/open_labrecorder.command
```

To test only the LabRecorder and local LSL recording chain, run the synthetic 256 Hz EEG smoke test:

```bash
.venv/bin/brainviz-lsl-smoke \
  data/derivatives/smoke/lsl-smoke.xdf \
  --json-out data/derivatives/smoke/lsl-smoke_qc.json
```

This command validates the software recording path only. It does not validate actual EPOC signal quality or the physical arrival time of photons at the display.

3. Check the live environment.

```bash
./scripts/psychopy-python -m brainviz_study.environment --live
```

4. Record a display-marker timing test before running the main experiment.

```bash
./scripts/run_timing_validation.command \
  --participant PILOT001 --session S001 --run 1
```

5. After the timing XDF is created, run QC with the Insight profile. `--headset auto` selects the same profile from the observed channel names.

```bash
.venv/bin/brainviz-xdf-qc /path/to/timing.xdf \
  --headset insight \
  --protocol timing \
  --json-out data/derivatives/timing_qc.json
```

6. Rehearse the participant-facing display before fitting the headset. Press `SPACE` to continue and `ESC` to abort.

```bash
./scripts/run_screen_rehearsal.command
```

7. After the equipment test passes, run the main experiment with the fixed sentence order.

```bash
./scripts/run_experiment.command \
  --config config/experiment.fixed.toml \
  --participant PILOT001 --session S001 --run 1 --list-id FIXED
```

## Development Environment

Offline XDF code and tests run in a standard Python environment. PsychoPy uses the Python 3.11 interpreter bundled with the application and therefore is not installed in the project virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[live,dev]'
pytest
```

## EEG Analysis

Analysis parameters are frozen in `config/analysis.toml`. To create preprocessing derivatives and a cohort descriptive report from all participant XDF files, run:

```bash
.venv/bin/python -m pip install -e '.[analysis,dev]'
./scripts/run_preprocessing.command
./scripts/run_cohort_analysis.command
```

The default N400 window is 300-500 ms after target-word onset, and the default P600 window is 500-800 ms after final-predicate onset. Because the next word begins 550 ms after target-word onset, target-locked P600 is not used in the primary analysis. See the [EEG Analysis Pipeline](docs/analysis_pipeline.md) for all criteria and output files.

See the [Classifier V2 Exploratory Pipeline](docs/classifier_v2.md) for ROI reduction, nested LOSO evaluation, item stress tests, and pseudo-trial analysis while retaining the original classification results. See the [Final Results Package](docs/final_results_package.md) for packaging ERP, V1/V2 classification, and participant-level results into presentation figures, tables, a Korean results narrative, and a SHA-256 manifest. The [Surprisal Analysis](docs/surprisal_analysis.md) defines the contract and interpretation boundaries for scoring all 120 stimuli with a frozen base language model and joining those scores to preserved N400 data.

```bash
.venv/bin/python -m pip install -e '.[analysis,llm,dev]'
./scripts/run_surprisal_analysis.command
```

Use the isolated mock pipeline to validate result-generation code without real participant data. All mock XDF files and outputs are created only under `data/mock/` and must never be included in real analyses. See the [Mock Analysis Pipeline](docs/mock_analysis_pipeline.md) for usage and interpretation boundaries.

```bash
./scripts/run_mock_analysis.command
```

After receiving the video-coding CSV files, generate model-ready trial tables without overwriting source data. File placement and time-alignment procedures are documented in the [Video Annotation Pipeline](docs/video_annotation_pipeline.md).

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

## Data Principles

- Do not use participant names, email addresses, or student IDs as identifiers.
- Store source XDF files and behavioral logs under `data/sourcedata/`; they are excluded from Git.
- Never modify source data. Generate QC and preprocessing outputs under `data/derivatives/`.
- Obtain each trial's condition, target position, and language-model scores from the preregistered stimulus manifest.
- All participants receive the same fixed `presentation_order`; the runtime does not reshuffle trials.

## Public Repository Data Scope

This repository does not contain human-participant XDF files, videos, manually coded movement annotations, local operating records, or generated derivatives. The public repository includes only software, a de-identified stimulus manifest, blank annotation templates, and reproducibility documentation.
