# Acquisition and Time-Alignment Design

## 1. Single-Mac Pipeline

```text
Insight 2.0
  -> EMOTIV Launcher / CortexService
  -> EmotivPRO EEG LSL outlet (double64, Sample)
  -> LabRecorder

PsychoPy RSVP task
  -> win.callOnFlip(marker_callback)
  -> BrainVizMarkers LSL outlet (string JSON)
  -> LabRecorder

LabRecorder
  -> stores EEG + markers in one XDF file
```

Running every process on one Mac removes between-computer clock offsets, but it does not remove the display delay or EPOC wireless and processing latency.

## 2. Which Time Is the Reference?

The pipeline contains four distinct timing layers.

| Layer | Meaning | Use |
|---|---|---|
| Physical display onset | The moment the pixels physically change | Reference for photodiode validation |
| PsychoPy flip marker | The time an LSL marker is sent immediately after `win.flip()` | ERP epoch event |
| XDF `time_stamps` | Per-stream timestamps synchronized and dejittered by pyxdf | Shared EEG-marker analysis axis |
| EMOTIV payload `Timestamp` | Unix epoch value in the first column of each EEG row | Device diagnostics and secondary comparison only |

EEG and markers are aligned exclusively through XDF `time_stamps`. The payload `Timestamp` and XDF time have different clock origins and must not be directly subtracted or merged.

The default is to keep clock synchronization and dejittering enabled in `pyxdf.load_xdf()`. The clock-correction mechanism follows the [official LSL time-synchronization documentation](https://github.com/sccn/labstreaminglayer/blob/master/docs/info/time_synchronization.rst).

## 3. Marker Emission Point

Sending a marker after drawing a stimulus but before the display refresh can place the marker earlier than the actual visual update. This repository fixes the following order:

```python
stimulus.draw()
window.callOnFlip(send_marker, event_payload)
flip_time = window.flip()
```

PsychoPy's `callOnFlip()` executes the callback immediately after the next flip: [PsychoPy Window API](https://psychopy.org/api/visual/window.html).

Each marker sample is a single JSON string containing `event_id`, `code`, `run_id`, `trial`, `item_id`, `condition`, and `segment_position`. The primary analysis onset is `TARGET_ONSET`.

## 4. Interpreting Emotiv Latency

According to EMOTIV documentation, real-time arrival latency from headset measurement through Cortex processing is approximately 80-140 ms depending on wireless conditions, while native recordings receive timestamp correction after recording ends. That correction describes EmotivPRO's internal recording and export process and must not be interpreted as a guarantee of physical latency for a real-time LSL XDF stream: [EMOTIV timestamp correction](https://emotiv.gitbook.io/emotivpro-v3/managing-your-eeg-data-recordings/timestamp-correction).

The following two claims must therefore remain separate:

- **Software alignment:** markers and EEG samples occupy a consistent shared axis within the XDF file.
- **Physical onset accuracy:** the actual difference between the pixel change and the timestamp assigned to EEG has been measured.

XDF QC evaluates the first claim. A photodiode or high-speed-camera pilot must measure the second separately.

## 5. Operating Sequence

1. Connect the Mac to power and disable notifications, automatic brightness, True Tone, and display sleep.
2. Power on the Insight and confirm its connection in Launcher.
3. Confirm the Insight five-channel layout and 128 SPS status in EmotivPRO.
4. Verify contact quality and EEG in EmotivPRO, then start the EEG LSL outlet.
5. Run `./scripts/open_labrecorder.command`.
6. Start either the experiment or timing validation.
7. The program preflight locates the EEG stream and creates the marker outlet.
8. Through LabRecorder RCS, the program updates and selects streams, sets the filename, and starts recording.
9. Continue to the participant instruction screen only after confirming that a new XDF file exists.
10. On normal completion, record a 0.5-second post-roll after `RUN_END`, then stop LabRecorder.
11. After the XDF file is completely closed, verify that it is not empty.
12. Immediately run `brainviz-xdf-qc --headset insight` on the generated XDF file.

Freeze the EPOC X connection method and sampling rate before starting a cohort. The current cohort preserves the same Bluetooth 128 SPS configuration used for existing participants and specifies `--headset epoc-x --require-srate 128` during QC. A separate cohort using the USB receiver and 256 SPS must apply that configuration to every participant. Marker generation and XDF alignment are otherwise unchanged.

`open_labrecorder.command` forces a new instance with macOS `open -n ... --args` and reports success only after the RCS port is open. It intentionally does not reuse an existing LabRecorder instance because that process may retain a different RCS configuration.

LabRecorder 1.17's RCS `OK` response confirms command receipt, not successful recording. Immediately after starting, the program checks that the new XDF file **exists**. In this LabRecorder version, the file can appear as zero bytes during recording and be flushed only when recording stops, so the program checks existence at startup and a size greater than zero at shutdown.

## 6. File Layout

```text
data/sourcedata/sub-P001/ses-S001/eeg/
  sub-P001_ses-S001_task-sentence_run-001_eeg.xdf
  sub-P001_ses-S001_task-sentence_run-001_events.tsv

data/derivatives/qc/
  sub-P001_ses-S001_task-sentence_run-001_qc.json
```

XDF files are immutable source data. Participant IDs must be de-identified BIDS labels.
