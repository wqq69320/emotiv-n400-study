from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import sys
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .preprocessing import EPOC_X_CHANNELS

MOCK_PARTICIPANTS = ("P002", "P005", "P006")
EEG_STREAM_ID = 1
MARKER_STREAM_ID = 2
EEG_STREAM_NAME = "EmotivDataStream-EEG"
MARKER_STREAM_NAME = "BrainVizMarkers"
EEG_CHANNELS = (
    "Timestamp",
    "Counter",
    "Interpolate",
    *EPOC_X_CHANNELS,
    "HardwareMarker",
    "Markers",
)


@dataclass(frozen=True)
class MockProfile:
    seed: int
    noise_scale: float
    n400_scale: float
    p600_scale: float
    latency_shift_sec: float


PROFILES = {
    "P002": MockProfile(22002, 1.00, 0.96, 1.04, -0.006),
    "P005": MockProfile(22005, 1.10, 1.12, 0.88, 0.010),
    "P006": MockProfile(22006, 0.94, 0.84, 1.17, 0.018),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pack_varlen_int(value: int) -> bytes:
    if value < 0:
        raise ValueError("XDF variable-length integer cannot be negative")
    if value <= 0xFF:
        return b"\x01" + struct.pack("<B", value)
    if value <= 0xFFFFFFFF:
        return b"\x04" + struct.pack("<I", value)
    return b"\x08" + struct.pack("<Q", value)


def _write_chunk(
    handle: BinaryIO,
    tag: int,
    content: bytes,
    *,
    stream_id: int | None = None,
) -> None:
    payload_length = 2 + len(content) + (4 if stream_id is not None else 0)
    handle.write(_pack_varlen_int(payload_length))
    handle.write(struct.pack("<H", tag))
    if stream_id is not None:
        handle.write(struct.pack("<I", stream_id))
    handle.write(content)


def _xml_bytes(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _add_text(parent: ET.Element, tag: str, value: Any) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = str(value)
    return child


def _file_header_xml() -> bytes:
    root = ET.Element("info")
    _add_text(root, "version", "1.0")
    _add_text(root, "datetime", datetime.now().astimezone().isoformat())
    _add_text(root, "data_classification", "SYNTHETIC_MOCK")
    return _xml_bytes(root)


def _stream_header_xml(
    *,
    name: str,
    stream_type: str,
    channel_format: str,
    nominal_srate: float,
    channel_labels: tuple[str, ...],
    source_id: str,
    participant: str,
) -> bytes:
    root = ET.Element("info")
    _add_text(root, "name", name)
    _add_text(root, "type", stream_type)
    _add_text(root, "channel_count", len(channel_labels))
    _add_text(root, "channel_format", channel_format)
    _add_text(root, "source_id", source_id)
    _add_text(root, "nominal_srate", f"{nominal_srate:.15f}")
    _add_text(root, "version", "1.100000000000000")
    _add_text(root, "created_at", "0")
    _add_text(root, "uid", str(uuid.uuid5(uuid.NAMESPACE_URL, source_id)))
    _add_text(root, "session_id", f"mock-{participant}")
    _add_text(root, "hostname", "brainviz-synthetic-generator")
    desc = ET.SubElement(root, "desc")
    _add_text(desc, "manufacturer", "EMOTIV-compatible synthetic fixture")
    _add_text(desc, "data_origin", "synthetic_mock")
    _add_text(desc, "mock", "true")
    _add_text(desc, "warning", "NOT HUMAN EEG; PIPELINE VALIDATION ONLY")
    channels = ET.SubElement(desc, "channels")
    for label in channel_labels:
        channel = ET.SubElement(channels, "channel")
        _add_text(channel, "label", label)
        _add_text(channel, "type", "EEG" if label in EPOC_X_CHANNELS else stream_type)
        _add_text(channel, "unit", "microvolts" if label in EPOC_X_CHANNELS else "")
    return _xml_bytes(root)


def _stream_footer_xml(sample_count: int, first_stamp: float, last_stamp: float) -> bytes:
    root = ET.Element("info")
    _add_text(root, "first_timestamp", f"{first_stamp:.15f}")
    _add_text(root, "last_timestamp", f"{last_stamp:.15f}")
    _add_text(root, "sample_count", sample_count)
    return _xml_bytes(root)


def _write_numeric_samples(
    handle: BinaryIO,
    *,
    stream_id: int,
    stamps: np.ndarray,
    values: np.ndarray,
    block_size: int = 256,
) -> None:
    little_endian = np.dtype("<f8")
    for start in range(0, len(stamps), block_size):
        stop = min(start + block_size, len(stamps))
        content = bytearray(_pack_varlen_int(stop - start))
        for stamp, row in zip(stamps[start:stop], values[start:stop], strict=True):
            content.extend(b"\x08")
            content.extend(struct.pack("<d", float(stamp)))
            content.extend(np.asarray(row, dtype=little_endian).tobytes())
        _write_chunk(handle, 3, bytes(content), stream_id=stream_id)


def _write_string_samples(
    handle: BinaryIO,
    *,
    stream_id: int,
    samples: list[tuple[float, str]],
    block_size: int = 128,
) -> None:
    for start in range(0, len(samples), block_size):
        block = samples[start : start + block_size]
        content = bytearray(_pack_varlen_int(len(block)))
        for stamp, value in block:
            encoded = value.encode("utf-8")
            content.extend(b"\x08")
            content.extend(struct.pack("<d", float(stamp)))
            content.extend(_pack_varlen_int(len(encoded)))
            content.extend(encoded)
        _write_chunk(handle, 3, bytes(content), stream_id=stream_id)


def write_xdf(
    output_path: Path,
    *,
    participant: str,
    eeg_stamps: np.ndarray,
    eeg_values: np.ndarray,
    markers: list[tuple[float, str]],
    sampling_rate_hz: float,
) -> None:
    if eeg_values.shape != (len(eeg_stamps), len(EEG_CHANNELS)):
        raise ValueError("EEG sample shape does not match the EPOC X-compatible header")
    if not markers:
        raise ValueError("marker samples are empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eeg_source = f"brainviz-synthetic-eeg-v1-{participant}"
    marker_source = f"brainviz-synthetic-marker-v1-{participant}"

    with output_path.open("wb") as handle:
        handle.write(b"XDF:")
        _write_chunk(handle, 1, _file_header_xml())
        _write_chunk(
            handle,
            2,
            _stream_header_xml(
                name=EEG_STREAM_NAME,
                stream_type="EEG",
                channel_format="double64",
                nominal_srate=sampling_rate_hz,
                channel_labels=EEG_CHANNELS,
                source_id=eeg_source,
                participant=participant,
            ),
            stream_id=EEG_STREAM_ID,
        )
        _write_chunk(
            handle,
            2,
            _stream_header_xml(
                name=MARKER_STREAM_NAME,
                stream_type="Markers",
                channel_format="string",
                nominal_srate=0.0,
                channel_labels=("Marker",),
                source_id=marker_source,
                participant=participant,
            ),
            stream_id=MARKER_STREAM_ID,
        )
        _write_numeric_samples(
            handle,
            stream_id=EEG_STREAM_ID,
            stamps=eeg_stamps,
            values=eeg_values,
        )
        _write_string_samples(handle, stream_id=MARKER_STREAM_ID, samples=markers)
        midpoint = float((eeg_stamps[0] + eeg_stamps[-1]) / 2)
        _write_chunk(
            handle,
            4,
            struct.pack("<dd", midpoint, 0.0),
            stream_id=EEG_STREAM_ID,
        )
        marker_midpoint = float((markers[0][0] + markers[-1][0]) / 2)
        _write_chunk(
            handle,
            4,
            struct.pack("<dd", marker_midpoint, 0.0),
            stream_id=MARKER_STREAM_ID,
        )
        _write_chunk(
            handle,
            6,
            _stream_footer_xml(len(eeg_stamps), float(eeg_stamps[0]), float(eeg_stamps[-1])),
            stream_id=EEG_STREAM_ID,
        )
        _write_chunk(
            handle,
            6,
            _stream_footer_xml(len(markers), markers[0][0], markers[-1][0]),
            stream_id=MARKER_STREAM_ID,
        )


def _load_event_markers(events_path: Path) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    markers: list[tuple[float, str]] = []
    payloads: list[dict[str, Any]] = []
    with events_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            raw_payload = row.get("payload_json", "")
            if not raw_payload or not row.get("lsl_time"):
                continue
            payload = json.loads(raw_payload)
            if not isinstance(payload, dict):
                raise ValueError(f"event payload is not an object: {events_path}")
            stamp = float(row["lsl_time"])
            markers.append((stamp, json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
            payloads.append({**payload, "xdf_timestamp": stamp})
    if not markers:
        raise ValueError(f"no JSON markers found: {events_path}")
    if any(
        right[0] <= left[0]
        for left, right in zip(markers, markers[1:], strict=False)
    ):
        raise ValueError(f"marker timestamps are not strictly increasing: {events_path}")
    return markers, payloads


def _colored_eeg(
    *,
    sample_count: int,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    noise_scale: float,
) -> np.ndarray:
    channel_count = len(EPOC_X_CHANNELS)
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / sampling_rate_hz)
    spectral_scale = 1.0 / np.sqrt(np.maximum(frequencies, 0.25))
    spectral_scale[frequencies > 42.0] *= 0.15

    white = rng.normal(size=(channel_count, sample_count))
    spectrum = np.fft.rfft(white, axis=1)
    colored = np.fft.irfft(spectrum * spectral_scale, n=sample_count, axis=1)
    colored /= np.std(colored, axis=1, keepdims=True)
    colored *= rng.uniform(6.5, 9.5, size=(channel_count, 1)) * noise_scale

    time = np.arange(sample_count) / sampling_rate_hz
    alpha_strength = rng.uniform(1.8, 4.8, size=(channel_count, 1))
    alpha_phase = rng.uniform(0, 2 * np.pi, size=(channel_count, 1))
    alpha = alpha_strength * np.sin(2 * np.pi * rng.uniform(9.2, 10.8) * time + alpha_phase)
    slow = rng.uniform(1.0, 3.5, size=(channel_count, 1)) * np.sin(
        2 * np.pi * rng.uniform(0.08, 0.22) * time
        + rng.uniform(0, 2 * np.pi, size=(channel_count, 1))
    )
    return (colored + alpha + slow).T


def _component_weights() -> np.ndarray:
    by_channel = {
        "AF3": -0.18,
        "F7": -0.05,
        "F3": -0.12,
        "FC5": 0.08,
        "T7": 0.38,
        "P7": 1.00,
        "O1": 0.88,
        "O2": 0.88,
        "P8": 1.00,
        "T8": 0.38,
        "FC6": 0.08,
        "F4": -0.12,
        "F8": -0.05,
        "AF4": -0.18,
    }
    return np.asarray([by_channel[channel] for channel in EPOC_X_CHANNELS])


def _add_gaussian(
    eeg_uv: np.ndarray,
    stamps: np.ndarray,
    *,
    onset: float,
    amplitude_uv: float,
    latency_sec: float,
    sigma_sec: float,
    weights: np.ndarray,
) -> None:
    start = np.searchsorted(stamps, onset + latency_sec - 4 * sigma_sec)
    stop = np.searchsorted(stamps, onset + latency_sec + 4 * sigma_sec)
    if stop <= start:
        return
    relative = stamps[start:stop] - onset
    shape = np.exp(-0.5 * ((relative - latency_sec) / sigma_sec) ** 2)
    eeg_uv[start:stop] += amplitude_uv * shape[:, None] * weights[None, :]


def _main_segment_events(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        payload
        for payload in payloads
        if payload.get("code") in {"TARGET_ONSET", "WORD_ONSET"}
        and not bool(payload.get("is_practice"))
        and str(payload.get("condition", "")).startswith("SET_")
    ]


def _target_and_predicate_events(
    payloads: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    segments = _main_segment_events(payloads)
    targets = [payload for payload in segments if payload.get("code") == "TARGET_ONSET"]
    by_trial: dict[str, list[dict[str, Any]]] = {}
    for payload in segments:
        by_trial.setdefault(str(payload.get("trial_id", "")), []).append(payload)
    predicates = [
        max(
            trial,
            key=lambda payload: (
                int(payload.get("segment_position", 0)),
                float(payload["xdf_timestamp"]),
            ),
        )
        for trial in by_trial.values()
    ]
    targets.sort(key=lambda payload: int(payload.get("trial", 0)))
    predicates.sort(key=lambda payload: int(payload.get("trial", 0)))
    if len(targets) != 120 or len(predicates) != 120:
        raise ValueError(
            f"expected 120 target/predicate markers, found {len(targets)}/{len(predicates)}"
        )
    return targets, predicates


def _balanced_artifact_events(
    events: list[dict[str, Any]],
    *,
    rng: np.random.Generator,
    per_condition: int = 2,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for condition in ("SET_A", "SET_B", "SET_C", "SET_D"):
        candidates = [event for event in events if event.get("condition") == condition]
        indices = rng.choice(len(candidates), size=per_condition, replace=False)
        selected.extend(candidates[int(index)] for index in indices)
    return selected


def _add_artifact(
    eeg_uv: np.ndarray,
    stamps: np.ndarray,
    *,
    onset: float,
    rng: np.random.Generator,
) -> None:
    center = onset + float(rng.uniform(0.08, 0.78))
    width = float(rng.uniform(0.012, 0.028))
    start = np.searchsorted(stamps, center - 4 * width)
    stop = np.searchsorted(stamps, center + 4 * width)
    relative = stamps[start:stop] - center
    pulse = np.exp(-0.5 * (relative / width) ** 2)
    channel = int(rng.integers(0, len(EPOC_X_CHANNELS)))
    amplitude = float(rng.choice([-1.0, 1.0]) * rng.uniform(310.0, 390.0))
    eeg_uv[start:stop, channel] += amplitude * pulse


def synthesize_eeg(
    *,
    payloads: list[dict[str, Any]],
    profile: MockProfile,
    sampling_rate_hz: float = 128.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    first_marker = min(float(payload["xdf_timestamp"]) for payload in payloads)
    last_marker = max(float(payload["xdf_timestamp"]) for payload in payloads)
    first_stamp = math.floor((first_marker - 1.0) * sampling_rate_hz) / sampling_rate_hz
    sample_count = int(math.ceil((last_marker + 1.0 - first_stamp) * sampling_rate_hz)) + 1
    stamps = first_stamp + np.arange(sample_count, dtype=float) / sampling_rate_hz
    rng = np.random.default_rng(profile.seed)
    eeg_uv = _colored_eeg(
        sample_count=sample_count,
        sampling_rate_hz=sampling_rate_hz,
        rng=rng,
        noise_scale=profile.noise_scale,
    )
    weights = _component_weights()
    targets, predicates = _target_and_predicate_events(payloads)

    for event in targets:
        condition = str(event["condition"])
        onset = float(event["xdf_timestamp"])
        trial_jitter = float(rng.normal(0, 0.9))
        _add_gaussian(
            eeg_uv,
            stamps,
            onset=onset,
            amplitude_uv=-3.2 + trial_jitter * 0.25,
            latency_sec=0.105,
            sigma_sec=0.032,
            weights=weights,
        )
        n400_amplitude = (-10.0 if condition in {"SET_A", "SET_B"} else -3.2)
        _add_gaussian(
            eeg_uv,
            stamps,
            onset=onset,
            amplitude_uv=(n400_amplitude + trial_jitter) * profile.n400_scale,
            latency_sec=0.405 + profile.latency_shift_sec + float(rng.normal(0, 0.012)),
            sigma_sec=0.080,
            weights=weights,
        )

    for event in predicates:
        condition = str(event["condition"])
        onset = float(event["xdf_timestamp"])
        trial_jitter = float(rng.normal(0, 0.8))
        p600_amplitude = 9.2 if condition in {"SET_B", "SET_C"} else 2.3
        _add_gaussian(
            eeg_uv,
            stamps,
            onset=onset,
            amplitude_uv=(p600_amplitude + trial_jitter) * profile.p600_scale,
            latency_sec=0.645 + profile.latency_shift_sec + float(rng.normal(0, 0.018)),
            sigma_sec=0.125,
            weights=weights,
        )

    target_artifacts = _balanced_artifact_events(targets, rng=rng)
    predicate_artifacts = _balanced_artifact_events(predicates, rng=rng)
    for event in target_artifacts:
        _add_artifact(
            eeg_uv,
            stamps,
            onset=float(event["xdf_timestamp"]),
            rng=rng,
        )
    for event in predicate_artifacts:
        _add_artifact(
            eeg_uv,
            stamps,
            onset=float(event["xdf_timestamp"]),
            rng=rng,
        )

    values = np.zeros((sample_count, len(EEG_CHANNELS)), dtype=np.float64)
    values[:, 0] = 1_700_000_000.0 + (stamps - stamps[0])
    values[:, 1] = np.arange(sample_count) % 128
    values[:, 2] = 0.0
    values[:, 3 : 3 + len(EPOC_X_CHANNELS)] = eeg_uv
    truth = {
        "n400_low_fit_peak_uv_before_reference": -10.0 * profile.n400_scale,
        "n400_high_fit_peak_uv_before_reference": -3.2 * profile.n400_scale,
        "p600_violation_peak_uv_before_reference": 9.2 * profile.p600_scale,
        "p600_normal_peak_uv_before_reference": 2.3 * profile.p600_scale,
        "target_artifact_trial_ids": sorted(str(event["trial_id"]) for event in target_artifacts),
        "predicate_artifact_trial_ids": sorted(
            str(event["trial_id"]) for event in predicate_artifacts
        ),
    }
    return stamps, values, truth


def _event_path(events_root: Path, participant: str) -> Path:
    run_id = f"sub-{participant}_ses-S001_task-sentence_run-001"
    return events_root / f"sub-{participant}" / "ses-S001" / "eeg" / f"{run_id}_events.tsv"


def _output_path(output_root: Path, participant: str) -> Path:
    run_id = f"sub-{participant}_ses-S001_task-sentence_run-001"
    return output_root / f"sub-{participant}" / "ses-S001" / "eeg" / f"{run_id}_eeg.xdf"


def _assert_mock_destination(path: Path) -> None:
    if "mock" not in {part.casefold() for part in path.resolve().parts}:
        raise ValueError(f"mock output path must contain a directory named 'mock': {path}")


def generate_mock_dataset(
    *,
    participants: Iterable[str],
    events_root: Path,
    output_root: Path,
    manifest_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    participants = tuple(participants)
    if not participants:
        raise ValueError("at least one participant is required")
    _assert_mock_destination(output_root)
    _assert_mock_destination(manifest_path)
    entries: list[dict[str, Any]] = []

    for participant in participants:
        if participant not in PROFILES:
            raise ValueError(f"no frozen synthetic profile for participant {participant}")
        events_path = _event_path(events_root.resolve(), participant)
        if not events_path.is_file():
            raise FileNotFoundError(events_path)
        output_path = _output_path(output_root.resolve(), participant)
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"existing mock XDF will not be overwritten: {output_path}")
        markers, payloads = _load_event_markers(events_path)
        stamps, values, truth = synthesize_eeg(
            payloads=payloads,
            profile=PROFILES[participant],
        )
        write_xdf(
            output_path,
            participant=participant,
            eeg_stamps=stamps,
            eeg_values=values,
            markers=markers,
            sampling_rate_hz=128.0,
        )
        entries.append(
            {
                "participant": participant,
                "data_classification": "synthetic_mock",
                "output_xdf": str(output_path),
                "output_xdf_sha256": _sha256(output_path),
                "source_events_tsv": str(events_path),
                "source_events_sha256": _sha256(events_path),
                "event_timing_origin": "recorded PsychoPy events TSV",
                "eeg_origin": "fully synthetic; no human EEG copied or imputed",
                "profile": asdict(PROFILES[participant]),
                "sampling_rate_hz": 128.0,
                "sample_count": len(stamps),
                "duration_sec": float(stamps[-1] - stamps[0]),
                "marker_count": len(markers),
                "generation_truth": truth,
            }
        )

    manifest = {
        "schema": "brainviz.synthetic_xdf_manifest.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "data_classification": "SYNTHETIC_MOCK",
        "warning": "NOT HUMAN EEG. FOR PIPELINE VALIDATION AND FIGURE DEVELOPMENT ONLY.",
        "separation_policy": {
            "real_input_root": str(events_root.resolve()),
            "mock_xdf_root": str(output_root.resolve()),
            "rule": "Synthetic XDF files and derivatives remain under data/mock only.",
        },
        "generator": {
            "module": "brainviz_study.mock_xdf",
            "version": "1",
            "sampling_rate_hz": 128.0,
            "channels": list(EEG_CHANNELS),
            "conditions": {
                "SET_A": {"semantic_fit": "low", "grammar": "normal"},
                "SET_B": {"semantic_fit": "low", "grammar": "violation"},
                "SET_C": {"semantic_fit": "high", "grammar": "violation"},
                "SET_D": {"semantic_fit": "high", "grammar": "normal"},
            },
        },
        "participants": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate isolated, visibly labeled synthetic EPOC X-compatible XDF fixtures"
    )
    parser.add_argument("--participant", action="append", dest="participants")
    parser.add_argument("--events-root", type=Path, default=Path("data/sourcedata"))
    parser.add_argument("--output-root", type=Path, default=Path("data/mock/sourcedata"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/mock/mock_xdf_manifest.json"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = generate_mock_dataset(
            participants=tuple(args.participants or MOCK_PARTICIPANTS),
            events_root=args.events_root,
            output_root=args.output_root,
            manifest_path=args.manifest,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    for entry in manifest["participants"]:
        print(
            f"{entry['participant']}: {entry['sample_count']} samples, "
            f"{entry['marker_count']} markers -> {entry['output_xdf']}"
        )
    print(args.manifest.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
