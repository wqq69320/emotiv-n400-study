from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyxdf

from .analysis_config import AnalysisConfig, MeasurementWindow, load_analysis_config
from .observer import (
    annotate_feature_rows,
    load_observer_events,
    observer_events_path,
    observer_overlap_rows,
)
from .xdf_qc import (
    analyze_alignment,
    analyze_eeg_stream,
    analyze_marker_stream,
    as_2d_array,
    channel_labels,
    parse_marker,
    select_eeg_index,
    select_marker_index,
    stream_info_value,
)

EPOC_X_CHANNELS = (
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
)
RUN_ID_PATTERN = re.compile(
    r"^sub-(?P<participant>[A-Za-z0-9]+)_ses-(?P<session>[A-Za-z0-9]+)_"
    r"task-(?P<task>[A-Za-z0-9]+)_run-(?P<run>[0-9]+)$"
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _marker_value(value: Any) -> str:
    while isinstance(value, list):
        if not value:
            return ""
        value = value[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def extract_marker_records(stream: dict[str, Any]) -> list[dict[str, Any]]:
    series = as_2d_array(stream.get("time_series", []))
    stamps = np.asarray(stream.get("time_stamps", []), dtype=float)
    if len(series) != len(stamps):
        raise ValueError("marker sample 수와 timestamp 수가 다릅니다.")

    records: list[dict[str, Any]] = []
    for stamp, row in zip(stamps, series, strict=True):
        _, payload = parse_marker(_marker_value(row[0]))
        if payload is None:
            raise ValueError("분석용 marker가 JSON payload가 아닙니다.")
        record = dict(payload)
        record["xdf_timestamp"] = float(stamp)
        records.append(record)
    return records


def load_event_records(path: str | Path) -> list[dict[str, Any]]:
    """Load the event payloads saved by the experiment when XDF markers are absent."""
    source = Path(path).expanduser().resolve()
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"trial_type", "lsl_time", "payload_json"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{source}: events.tsv 열이 없습니다: {sorted(missing)}")
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            payload_text = (row.get("payload_json") or "").strip()
            timestamp_text = (row.get("lsl_time") or "").strip()
            if not payload_text or not timestamp_text:
                raise ValueError(f"{source}:{row_number}: payload_json/lsl_time이 비어 있습니다.")
            try:
                payload = json.loads(payload_text)
                timestamp = float(timestamp_text)
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(f"{source}:{row_number}: event를 해석할 수 없습니다.") from error
            if not isinstance(payload, dict):
                raise ValueError(f"{source}:{row_number}: payload_json이 JSON object가 아닙니다.")
            code = str(payload.get("code", ""))
            if code != (row.get("trial_type") or "").strip():
                raise ValueError(
                    f"{source}:{row_number}: trial_type/code 불일치: "
                    f"{row.get('trial_type')!r}/{code!r}"
                )
            event_id = str(payload.get("event_id", ""))
            if not event_id or event_id in seen_ids:
                raise ValueError(
                    f"{source}:{row_number}: event_id가 없거나 중복됩니다: {event_id!r}"
                )
            seen_ids.add(event_id)
            record = dict(payload)
            record["xdf_timestamp"] = timestamp
            records.append(record)
    if not records:
        raise ValueError(f"{source}: event가 없습니다.")
    if any(
        float(current["xdf_timestamp"]) <= float(previous["xdf_timestamp"])
        for previous, current in zip(records, records[1:], strict=False)
    ):
        raise ValueError(f"{source}: event timestamp가 단조 증가하지 않습니다.")
    return records


def marker_stream_from_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build an in-memory marker stream for shared QC calculations."""
    payloads = []
    stamps = []
    for record in records:
        payload = {key: value for key, value in record.items() if key != "xdf_timestamp"}
        payloads.append([json.dumps(payload, ensure_ascii=False, separators=(",", ":"))])
        stamps.append(float(record["xdf_timestamp"]))
    return {
        "time_series": payloads,
        "time_stamps": np.asarray(stamps, dtype=float),
        "info": {
            "name": ["BrainVizEventsSidecar"],
            "type": ["Markers"],
            "nominal_srate": ["0"],
        },
    }


def _find_events_sidecar(source: Path) -> Path:
    matches = sorted(source.parent.glob("*_events.tsv"))
    if len(matches) != 1:
        raise ValueError(
            f"marker 없는 XDF와 결합할 events.tsv를 하나로 확정할 수 없습니다: "
            f"{[str(path) for path in matches]}"
        )
    return matches[0].resolve()


def select_anchor_records(
    records: list[dict[str, Any]],
    *,
    anchor: str,
    conditions: tuple[str, ...],
) -> list[dict[str, Any]]:
    condition_set = set(conditions)
    segment_records = [
        record
        for record in records
        if record.get("code") in {"TARGET_ONSET", "WORD_ONSET"}
        and not bool(record.get("is_practice"))
        and record.get("condition") in condition_set
    ]

    if anchor == "target":
        selected = [record for record in segment_records if record.get("code") == "TARGET_ONSET"]
    elif anchor == "predicate":
        by_trial: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in segment_records:
            by_trial[str(record.get("trial_id", ""))].append(record)
        selected = []
        for trial_id, trial_records in by_trial.items():
            if not trial_id:
                raise ValueError("segment marker에 trial_id가 없습니다.")
            selected.append(
                max(
                    trial_records,
                    key=lambda record: (
                        int(record.get("segment_position", 0)),
                        float(record["xdf_timestamp"]),
                    ),
                )
            )
    else:
        raise ValueError(f"지원하지 않는 epoch anchor: {anchor}")

    selected.sort(key=lambda record: (int(record.get("trial", 0)), record["xdf_timestamp"]))
    trial_ids = [str(record.get("trial_id", "")) for record in selected]
    if any(not trial_id for trial_id in trial_ids):
        raise ValueError(f"{anchor} marker에 trial_id가 없습니다.")
    if len(trial_ids) != len(set(trial_ids)):
        duplicates = sorted(trial_id for trial_id, count in Counter(trial_ids).items() if count > 1)
        raise ValueError(f"{anchor} marker의 trial_id가 중복됩니다: {duplicates}")
    return selected


def _load_stimulus_manifest(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["trial_id"]: row
        for row in rows
        if row.get("is_practice", "").strip().casefold() not in {"true", "1", "yes", "y"}
    }


def validate_anchor_records(
    records: list[dict[str, Any]],
    *,
    manifest: dict[str, dict[str, str]],
    expected_trials: int,
    anchor: str,
) -> None:
    if len(records) != expected_trials:
        raise ValueError(
            f"{anchor} main trial 수가 {len(records)}개입니다; 예상={expected_trials}"
        )
    errors: list[str] = []
    for record in records:
        trial_id = str(record["trial_id"])
        stimulus = manifest.get(trial_id)
        if stimulus is None:
            errors.append(f"manifest에 {trial_id} 없음")
            continue
        if record.get("condition") != stimulus.get("condition"):
            errors.append(
                f"{trial_id} condition 불일치: marker={record.get('condition')} "
                f"manifest={stimulus.get('condition')}"
            )
    if errors:
        raise ValueError("stimulus/marker 검증 실패: " + "; ".join(errors[:10]))


def nearest_sample_indices(reference: np.ndarray, events: np.ndarray) -> np.ndarray:
    if reference.size == 0:
        raise ValueError("EEG timestamp가 비어 있습니다.")
    positions = np.searchsorted(reference, events)
    right = np.clip(positions, 0, reference.size - 1)
    left = np.clip(positions - 1, 0, reference.size - 1)
    choose_left = np.abs(events - reference[left]) <= np.abs(reference[right] - events)
    return np.where(choose_left, left, right).astype(int)


def partition_epoch_records(
    records: list[dict[str, Any]],
    eeg_stamps: np.ndarray,
    *,
    tmin_sec: float,
    tmax_sec: float,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Split anchors by whether the complete epoch is present in the EEG recording."""
    if eeg_stamps.size == 0:
        raise ValueError("EEG timestamp가 비어 있습니다.")
    first = float(eeg_stamps[0])
    last = float(eeg_stamps[-1])
    available: list[dict[str, Any]] = []
    unavailable: list[tuple[dict[str, Any], str]] = []
    for record in records:
        onset = float(record["xdf_timestamp"])
        if onset + tmin_sec < first:
            unavailable.append((record, "EEG_START_BOUNDARY"))
        elif onset + tmax_sec > last:
            unavailable.append((record, "EEG_END_BOUNDARY"))
        else:
            available.append(record)
    return available, unavailable


def _run_identity(records: list[dict[str, Any]]) -> tuple[str, re.Match[str]]:
    run_ids = {str(record.get("run_id", "")) for record in records}
    run_ids.discard("")
    if len(run_ids) != 1:
        raise ValueError(f"marker에서 run_id를 하나로 확정할 수 없습니다: {sorted(run_ids)}")
    run_id = run_ids.pop()
    match = RUN_ID_PATTERN.fullmatch(run_id)
    if match is None:
        raise ValueError(f"run_id가 예상 형식이 아닙니다: {run_id}")
    return run_id, match


def _metadata_rows(records: list[dict[str, Any]], anchor: str) -> list[dict[str, Any]]:
    fields = (
        "trial",
        "trial_id",
        "item_id",
        "condition",
        "segment_position",
        "segment",
        "target_position",
    )
    return [
        {
            **{field: record.get(field, "") for field in fields},
            "anchor": anchor,
            "lsl_time": float(record["xdf_timestamp"]),
        }
        for record in records
    ]


def _build_raw(
    eeg_stream: dict[str, Any],
    *,
    config: AnalysisConfig,
    bad_channels: tuple[str, ...],
) -> tuple[Any, np.ndarray, float]:
    import mne

    labels = channel_labels(eeg_stream)
    missing = [channel for channel in EPOC_X_CHANNELS if channel not in labels]
    if missing:
        raise ValueError(f"EPOC X EEG 채널이 없습니다: {missing}")
    unknown_bad = sorted(set(bad_channels) - set(EPOC_X_CHANNELS))
    if unknown_bad:
        raise ValueError(f"알 수 없는 bad channel: {unknown_bad}")

    series = np.asarray(eeg_stream["time_series"], dtype=float)
    stamps = np.asarray(eeg_stream["time_stamps"], dtype=float)
    channel_indices = [labels.index(channel) for channel in EPOC_X_CHANNELS]
    data_volts = series[:, channel_indices].T * 1e-6
    nominal_srate = float(stream_info_value(eeg_stream, "nominal_srate", 0.0))
    if not math.isclose(
        nominal_srate,
        config.study.expected_sampling_rate_hz,
        abs_tol=0.1,
    ):
        raise ValueError(
            f"sampling rate가 {nominal_srate}Hz입니다; "
            f"설정={config.study.expected_sampling_rate_hz}Hz"
        )

    info = mne.create_info(
        ch_names=list(EPOC_X_CHANNELS),
        sfreq=nominal_srate,
        ch_types=["eeg"] * len(EPOC_X_CHANNELS),
    )
    raw = mne.io.RawArray(data_volts, info, verbose="ERROR")
    raw.set_montage("standard_1020", on_missing="raise", verbose="ERROR")
    raw.info["bads"] = list(bad_channels)
    raw.filter(
        l_freq=config.preprocessing.highpass_hz,
        h_freq=config.preprocessing.lowpass_hz,
        picks="eeg",
        method="fir",
        phase="zero-double",
        fir_design="firwin",
        n_jobs=1,
        verbose="ERROR",
    )
    if config.preprocessing.reference == "average":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    else:
        reference_channels = [
            channel.strip()
            for channel in config.preprocessing.reference.split(",")
            if channel.strip()
        ]
        if not reference_channels:
            raise ValueError("reference 설정이 비어 있습니다.")
        raw.set_eeg_reference(reference_channels, projection=False, verbose="ERROR")
    return raw, stamps, nominal_srate


def _create_epochs(
    raw: Any,
    eeg_stamps: np.ndarray,
    records: list[dict[str, Any]],
    *,
    anchor: str,
    config: AnalysisConfig,
) -> tuple[Any, list[dict[str, Any]]]:
    import mne
    import pandas as pd

    condition_codes = {
        condition: index + 1 for index, condition in enumerate(config.condition_names)
    }
    event_times = np.asarray([record["xdf_timestamp"] for record in records], dtype=float)
    samples = nearest_sample_indices(eeg_stamps, event_times)
    events = np.column_stack(
        (
            samples,
            np.zeros(len(samples), dtype=int),
            [condition_codes[str(record["condition"])] for record in records],
        )
    ).astype(int)
    metadata_rows = _metadata_rows(records, anchor)
    metadata = pd.DataFrame(metadata_rows)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=condition_codes,
        tmin=config.epochs.tmin_sec,
        tmax=config.epochs.tmax_sec,
        baseline=(
            config.epochs.baseline_tmin_sec,
            config.epochs.baseline_tmax_sec,
        ),
        reject={"eeg": config.preprocessing.reject_peak_to_peak_uv * 1e-6},
        flat={"eeg": config.preprocessing.flat_peak_to_peak_uv * 1e-6},
        preload=True,
        detrend=None,
        event_repeated="error",
        reject_by_annotation=True,
        metadata=metadata,
        verbose="ERROR",
    )
    return epochs, metadata_rows


def _epoch_feature_rows(
    epochs: Any,
    metadata_rows: list[dict[str, Any]],
    windows: tuple[MeasurementWindow, ...],
    *,
    participant: str,
    run_id: str,
) -> list[dict[str, Any]]:
    selected_to_epoch = {
        int(source_index): epoch_index
        for epoch_index, source_index in enumerate(epochs.selection)
    }
    data = epochs.get_data(copy=False)
    rows: list[dict[str, Any]] = []
    bads = set(epochs.info["bads"])

    for source_index, metadata in enumerate(metadata_rows):
        retained = source_index in selected_to_epoch
        reason = "|".join(epochs.drop_log[source_index]) if not retained else ""
        for window in windows:
            available_channels = [
                channel
                for channel in window.channels
                if channel in epochs.ch_names and channel not in bads
            ]
            if not available_channels:
                raise ValueError(
                    f"{window.name} ROI에 사용할 정상 채널이 없습니다: {window.channels}"
                )
            amplitude_uv: float | None = None
            if retained:
                epoch_index = selected_to_epoch[source_index]
                channel_indices = [epochs.ch_names.index(channel) for channel in available_channels]
                time_mask = (epochs.times >= window.tmin_sec) & (epochs.times <= window.tmax_sec)
                amplitude_uv = float(
                    data[epoch_index, channel_indices][:, time_mask].mean() * 1e6
                )
            rows.append(
                {
                    "participant": participant,
                    "run_id": run_id,
                    **metadata,
                    "window": window.name,
                    "window_tmin_sec": window.tmin_sec,
                    "window_tmax_sec": window.tmax_sec,
                    "roi_channels": ",".join(available_channels),
                    "retained": retained,
                    "rejection_reason": reason,
                    "amplitude_uv": amplitude_uv,

                }
            )
    return rows


def _waveform_rows(
    epochs: Any,
    windows: tuple[MeasurementWindow, ...],
) -> tuple[list[Any], list[dict[str, Any]]]:
    evokeds: list[Any] = []
    rows: list[dict[str, Any]] = []
    bads = set(epochs.info["bads"])
    for condition in epochs.event_id:
        condition_epochs = epochs[condition]
        if len(condition_epochs) == 0:
            continue
        evoked = condition_epochs.average()
        evoked.comment = condition
        evokeds.append(evoked)
        for window in windows:
            channels = [
                channel
                for channel in window.channels
                if channel in evoked.ch_names and channel not in bads
            ]
            channel_indices = [evoked.ch_names.index(channel) for channel in channels]
            waveform_uv = evoked.data[channel_indices].mean(axis=0) * 1e6
            for time_sec, amplitude_uv in zip(evoked.times, waveform_uv, strict=True):
                rows.append(
                    {
                        "anchor": window.anchor,
                        "window": window.name,
                        "condition": condition,
                        "roi_channels": ",".join(channels),
                        "n_epochs": len(condition_epochs),
                        "time_sec": float(time_sec),
                        "amplitude_uv": float(amplitude_uv),
                    }
                )
    return evokeds, rows


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"출력할 행이 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_participant_qc(
    waveform_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    *,
    config: AnalysisConfig,
    participant: str,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows = list(config.windows)
    figure, axes = plt.subplots(
        len(windows),
        2,
        figsize=(12, max(4, 3.7 * len(windows))),
        squeeze=False,
    )
    colors = {
        "SET_A": "#D1495B",
        "SET_B": "#7B2CBF",
        "SET_C": "#00798C",
        "SET_D": "#2A9D4B",
    }

    for row_index, window in enumerate(windows):
        waveform_axis = axes[row_index, 0]
        retention_axis = axes[row_index, 1]
        window_waveforms = [row for row in waveform_rows if row["window"] == window.name]
        for condition in config.condition_names:
            condition_rows = [
                row for row in window_waveforms if row["condition"] == condition
            ]
            if not condition_rows:
                continue
            waveform_axis.plot(
                [row["time_sec"] * 1000 for row in condition_rows],
                [row["amplitude_uv"] for row in condition_rows],
                label=condition,
                color=colors.get(condition),
                linewidth=1.4,
            )
        waveform_axis.axvline(0, color="#333333", linewidth=0.8)
        waveform_axis.axhline(0, color="#777777", linewidth=0.6)
        waveform_axis.axvspan(
            window.tmin_sec * 1000,
            window.tmax_sec * 1000,
            color="#BBBBBB",
            alpha=0.22,
        )
        waveform_axis.invert_yaxis()
        waveform_axis.set_title(f"{window.name.upper()} ({window.anchor} onset)")
        waveform_axis.set_xlabel("Time (ms)")
        waveform_axis.set_ylabel("Amplitude (uV, negative up)")
        waveform_axis.legend(frameon=False, ncol=2, fontsize=8)

        window_features = [row for row in feature_rows if row["window"] == window.name]
        retained_counts = Counter(
            row["condition"] for row in window_features if row["retained"]
        )
        total_counts = Counter(row["condition"] for row in window_features)
        conditions = list(config.condition_names)
        retention_axis.bar(
            conditions,
            [retained_counts[condition] for condition in conditions],
            color=[colors.get(condition, "#777777") for condition in conditions],
        )
        for index, condition in enumerate(conditions):
            retention_axis.text(
                index,
                retained_counts[condition] + 0.4,
                f"{retained_counts[condition]}/{total_counts[condition]}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        retention_axis.set_ylim(0, max(total_counts.values(), default=1) * 1.15)
        retention_axis.set_title("Retained epochs")
        retention_axis.set_ylabel("Trials")

    figure.suptitle(f"{participant} preprocessing QC", fontsize=14)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def preprocess_xdf(
    xdf_path: str | Path,
    *,
    config: AnalysisConfig,
    bad_channels: tuple[str, ...] = (),
    overwrite: bool = False,
    save_fif: bool = True,
) -> dict[str, Any]:
    import mne

    source = Path(xdf_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    streams, _ = pyxdf.load_xdf(
        str(source),
        synchronize_clocks=True,
        dejitter_timestamps=True,
    )
    eeg_stream = streams[select_eeg_index(streams)]
    marker_stream = streams[select_marker_index(streams)]
    source_eeg_qc = analyze_eeg_stream(eeg_stream)
    source_marker_qc = analyze_marker_stream(marker_stream)
    source_alignment = analyze_alignment(eeg_stream, marker_stream)
    if source_eeg_qc["non_monotonic_count"]:
        raise ValueError("EEG timestamp가 단조 증가하지 않습니다.")
    if source_eeg_qc["gap_count_over_100ms"]:
        raise ValueError("EEG에 100ms를 초과하는 sample gap이 있습니다.")
    if source_eeg_qc.get("interpolated_sample_count") not in {None, 0}:
        raise ValueError("EEG에 interpolated sample이 있습니다.")
    if source_alignment["marker_outside_eeg_count"]:
        raise ValueError("EEG 기록 범위 밖 marker가 있습니다.")
    marker_records = extract_marker_records(marker_stream)
    run_id, identity = _run_identity(marker_records)
    participant = identity.group("participant")
    session = identity.group("session")
    output_dir = (
        config.study.derivatives_root
        / f"sub-{participant}"
        / f"ses-{session}"
        / "eeg"
    )
    qc_path = output_dir / f"{run_id}_preprocessing_qc.json"
    if qc_path.exists() and not overwrite:
        raise FileExistsError(f"기존 derivative를 덮어쓰지 않습니다: {qc_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw, eeg_stamps, nominal_srate = _build_raw(
        eeg_stream,
        config=config,
        bad_channels=bad_channels,
    )
    manifest = _load_stimulus_manifest(config.study.stimuli_path)
    feature_rows: list[dict[str, Any]] = []
    waveform_rows: list[dict[str, Any]] = []
    anchor_qc: dict[str, Any] = {}
    anchor_records: dict[str, list[dict[str, Any]]] = {}
    unique_anchors = tuple(dict.fromkeys(window.anchor for window in config.windows))

    if save_fif:
        raw_path = output_dir / f"{run_id}_desc-filtered_raw.fif"
        raw.save(raw_path, overwrite=overwrite, verbose="ERROR")

    for anchor in unique_anchors:
        records = select_anchor_records(
            marker_records,
            anchor=anchor,
            conditions=config.condition_names,
        )
        anchor_records[anchor] = records
        validate_anchor_records(
            records,
            manifest=manifest,
            expected_trials=config.study.expected_main_trials,
            anchor=anchor,
        )
        epochs, metadata_rows = _create_epochs(
            raw,
            eeg_stamps,
            records,
            anchor=anchor,
            config=config,
        )
        windows = config.windows_for_anchor(anchor)
        feature_rows.extend(
            _epoch_feature_rows(
                epochs,
                metadata_rows,
                windows,
                participant=participant,
                run_id=run_id,
            )
        )
        evokeds, anchor_waveforms = _waveform_rows(epochs, windows)
        waveform_rows.extend(anchor_waveforms)

        before = Counter(str(row["condition"]) for row in metadata_rows)
        after = Counter(str(value) for value in epochs.metadata["condition"])
        event_times = np.asarray(
            [record["xdf_timestamp"] for record in records], dtype=float
        )
        event_samples = nearest_sample_indices(eeg_stamps, event_times)
        event_offsets_ms = np.abs(event_times - eeg_stamps[event_samples]) * 1000.0
        rejection_reasons = Counter(
            reason
            for drop_reasons in epochs.drop_log
            for reason in drop_reasons
            if reason not in {"IGNORED"}
        )
        anchor_qc[anchor] = {
            "before_by_condition": dict(sorted(before.items())),
            "retained_by_condition": dict(sorted(after.items())),
            "retained_total": len(epochs),
            "rejected_total": len(records) - len(epochs),
            "retained_fraction": len(epochs) / len(records) if records else 0.0,
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
            "nearest_sample_offset_median_ms": float(np.median(event_offsets_ms)),
            "nearest_sample_offset_max_ms": float(np.max(event_offsets_ms)),
        }

        if save_fif:
            epochs_path = output_dir / f"{run_id}_anchor-{anchor}_epo.fif"
            evoked_path = output_dir / f"{run_id}_anchor-{anchor}_ave.fif"
            epochs.save(epochs_path, overwrite=overwrite, verbose="ERROR")
            mne.write_evokeds(evoked_path, evokeds, overwrite=overwrite, verbose="ERROR")

    observer_source = observer_events_path(source, run_id)
    observer_report: dict[str, Any] | None = None
    observer_overlap_path: Path | None = None
    if observer_source.is_file():
        observer_events = load_observer_events(observer_source)
        retained = {
            (str(row["anchor"]), str(row["trial_id"])): bool(row["retained"])
            for row in feature_rows
        }
        overlap_rows = observer_overlap_rows(
            observer_events,
            marker_records=marker_records,
            anchor_records=anchor_records,
            epochs=config.epochs,
            annotations=config.observer_annotations,
            retained=retained,
        )
        annotate_feature_rows(feature_rows, overlap_rows)
        reference_summary: dict[str, Any] = {}
        for reference in sorted(
            {str(row["candidate_reference"]) for row in overlap_rows}
        ):
            reference_rows = [
                row
                for row in overlap_rows
                if row["candidate_reference"] == reference
            ]
            unique_epochs = {
                (str(row["anchor"]), str(row["trial_id"]))
                for row in reference_rows
            }
            retained_epochs = {
                (str(row["anchor"]), str(row["trial_id"]))
                for row in reference_rows
                if row["automatic_epoch_retained"]
            }
            reference_summary[reference] = {
                "overlapping_epoch_count": len(unique_epochs),
                "automatically_retained_overlap_count": len(retained_epochs),
            }
        observer_report = {
            "source": str(observer_source),
            "source_sha256": _file_sha256(observer_source),
            "event_count": len(observer_events),
            "configured_reference": config.observer_annotations.reference,
            "pre_padding_sec": config.observer_annotations.pre_padding_sec,
            "post_padding_sec": config.observer_annotations.post_padding_sec,
            "alignment_uncertainty_sec": (
                config.observer_annotations.alignment_uncertainty_sec
            ),
            "candidate_summary": reference_summary,
            "used_for_automatic_rejection": False,
        }
        if overlap_rows:
            observer_overlap_path = output_dir / f"{run_id}_observer_epoch_overlaps.tsv"
            _write_tsv(observer_overlap_path, overlap_rows)

    features_path = output_dir / f"{run_id}_trial_features.tsv"
    waveforms_path = output_dir / f"{run_id}_erp_waveforms.tsv"
    figure_path = output_dir / f"{run_id}_preprocessing_qc.png"
    _write_tsv(features_path, feature_rows)
    _write_tsv(waveforms_path, waveform_rows)
    _plot_participant_qc(
        waveform_rows,
        feature_rows,
        config=config,
        participant=participant,
        output_path=figure_path,
    )

    duration_sec = (
        float(eeg_stamps[-1] - eeg_stamps[0]) if len(eeg_stamps) > 1 else 0.0
    )
    observed_srate = (len(eeg_stamps) - 1) / duration_sec if duration_sec > 0 else 0.0
    report = {
        "schema": "brainviz.preprocessing_qc.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "participant": participant,
        "session": session,
        "run_id": run_id,
        "source_xdf": str(source),
        "source_xdf_sha256": _file_sha256(source),
        "analysis_config": str(config.path),
        "analysis_config_sha256": _file_sha256(config.path),
        "stimuli_sha256": _file_sha256(config.study.stimuli_path),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pyxdf": getattr(pyxdf, "__version__", "unknown"),
            "mne": mne.__version__,
        },
        "sampling_rate_nominal_hz": nominal_srate,
        "sampling_rate_observed_hz": observed_srate,
        "eeg_sample_count": len(eeg_stamps),
        "duration_sec": duration_sec,
        "channels": list(EPOC_X_CHANNELS),
        "bad_channels": list(bad_channels),
        "source_eeg_qc": source_eeg_qc,
        "source_marker_qc": source_marker_qc,
        "source_alignment": source_alignment,
        "preprocessing": asdict(config.preprocessing),
        "epochs": asdict(config.epochs),
        "observer_annotations": observer_report,
        "windows": [asdict(window) for window in config.windows],
        "anchor_qc": anchor_qc,
        "outputs": {
            "trial_features": str(features_path),
            "erp_waveforms": str(waveforms_path),
            "qc_figure": str(figure_path),
            "observer_epoch_overlaps": (
                str(observer_overlap_path) if observer_overlap_path else None
            ),
        },
    }
    with qc_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BrainViz EPOC X XDF 전처리 및 ERP derivative 생성"
    )
    parser.add_argument("xdf", nargs="+", type=Path, help="분석할 XDF 파일")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/analysis.toml"),
    )
    parser.add_argument(
        "--bad-channel",
        action="append",
        default=[],
        help="사전 판정된 불량 채널; 여러 번 지정 가능",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="이미 전처리된 run은 오류 없이 건너뜁니다.",
    )
    parser.add_argument("--no-save-fif", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_analysis_config(args.config)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1

    for xdf_path in args.xdf:
        try:
            report = preprocess_xdf(
                xdf_path,
                config=config,
                bad_channels=tuple(args.bad_channel),
                overwrite=args.overwrite,
                save_fif=not args.no_save_fif,
            )
        except FileExistsError as error:
            if args.skip_existing:
                print(f"SKIP: {xdf_path} ({error})")
                continue
            print(str(error), file=sys.stderr)
            return 1
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
            print(f"{xdf_path}: {error}", file=sys.stderr)
            return 1
        target_qc = report["anchor_qc"].get("target", {})
        predicate_qc = report["anchor_qc"].get("predicate", {})
        print(
            f"{report['participant']}: "
            f"target={target_qc.get('retained_total', 0)}/120, "
            f"predicate={predicate_qc.get('retained_total', 0)}/120"
        )
        print(report["outputs"]["qc_figure"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
