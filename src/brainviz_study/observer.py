from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analysis_config import EpochConfig, ObserverAnnotationConfig


@dataclass(frozen=True)
class ObserverEvent:
    index: int
    onset_sec: float
    duration_sec: float
    trial_type: str
    description: str
    time_reference: str
    source: str


def observer_events_path(xdf_path: Path, run_id: str) -> Path:
    session_dir = xdf_path.parent.parent
    return session_dir / "beh" / f"{run_id}_observer_events.tsv"


def load_observer_events(path: str | Path) -> list[ObserverEvent]:
    source = Path(path)
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "onset",
            "duration",
            "trial_type",
            "description",
            "time_reference",
            "source",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"observer event TSV 열이 없습니다: {sorted(missing)}")
        events = [
            ObserverEvent(
                index=index,
                onset_sec=float(row["onset"]),
                duration_sec=float(row["duration"]),
                trial_type=row["trial_type"].strip(),
                description=row["description"].strip(),
                time_reference=row["time_reference"].strip(),
                source=row["source"].strip(),
            )
            for index, row in enumerate(reader, start=1)
        ]
    if any(event.onset_sec < 0 or event.duration_sec < 0 for event in events):
        raise ValueError("observer event onset/duration은 0 이상이어야 합니다.")
    if any(not event.trial_type for event in events):
        raise ValueError("observer event trial_type이 비어 있습니다.")
    return events


def _reference_stamps(
    marker_records: list[dict[str, Any]], references: tuple[str, ...]
) -> dict[str, float]:
    code_to_reference = {
        "run_start": "RUN_START",
        "display_ready": "DISPLAY_READY",
        "block_start": "BLOCK_START",
    }
    stamps: dict[str, float] = {}
    for reference in references:
        code = code_to_reference[reference]
        matches = [
            float(record["xdf_timestamp"])
            for record in marker_records
            if record.get("code") == code
        ]
        if len(matches) != 1:
            raise ValueError(f"{code} marker가 하나가 아닙니다: {len(matches)}")
        stamps[reference] = matches[0]
    return stamps


def observer_overlap_rows(
    events: list[ObserverEvent],
    *,
    marker_records: list[dict[str, Any]],
    anchor_records: dict[str, list[dict[str, Any]]],
    epochs: EpochConfig,
    annotations: ObserverAnnotationConfig,
    retained: dict[tuple[str, str], bool],
) -> list[dict[str, Any]]:
    references = (
        ("run_start", "display_ready")
        if annotations.reference == "unknown"
        else (annotations.reference,)
    )
    reference_stamps = _reference_stamps(marker_records, references)
    rows: list[dict[str, Any]] = []

    for reference in references:
        reference_stamp = reference_stamps[reference]
        for event in events:
            artifact_start = (
                reference_stamp
                + event.onset_sec
                - annotations.pre_padding_sec
                - annotations.alignment_uncertainty_sec
            )
            artifact_end = (
                reference_stamp
                + event.onset_sec
                + event.duration_sec
                + annotations.post_padding_sec
                + annotations.alignment_uncertainty_sec
            )
            for anchor, records in anchor_records.items():
                for record in records:
                    epoch_start = float(record["xdf_timestamp"]) + epochs.tmin_sec
                    epoch_end = float(record["xdf_timestamp"]) + epochs.tmax_sec
                    overlap_sec = min(artifact_end, epoch_end) - max(
                        artifact_start, epoch_start
                    )
                    if overlap_sec <= 0:
                        continue
                    trial_id = str(record["trial_id"])
                    rows.append(
                        {
                            "candidate_reference": reference,
                            "observer_event_index": event.index,
                            "observer_onset_sec": event.onset_sec,
                            "observer_duration_sec": event.duration_sec,
                            "observer_trial_type": event.trial_type,
                            "observer_description": event.description,
                            "padding_before_sec": annotations.pre_padding_sec,
                            "padding_after_sec": annotations.post_padding_sec,
                            "alignment_uncertainty_sec": (
                                annotations.alignment_uncertainty_sec
                            ),
                            "anchor": anchor,
                            "trial": record.get("trial", ""),
                            "trial_id": trial_id,
                            "item_id": record.get("item_id", ""),
                            "condition": record.get("condition", ""),
                            "segment": record.get("segment", ""),
                            "overlap_sec": overlap_sec,
                            "automatic_epoch_retained": retained.get(
                                (anchor, trial_id), False
                            ),
                        }
                    )
    return rows


def annotate_feature_rows(
    feature_rows: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
) -> None:
    references = sorted({str(row["candidate_reference"]) for row in overlap_rows})
    overlap_types: dict[tuple[str, str, str], set[str]] = {}
    for row in overlap_rows:
        key = (
            str(row["candidate_reference"]),
            str(row["anchor"]),
            str(row["trial_id"]),
        )
        overlap_types.setdefault(key, set()).add(str(row["observer_trial_type"]))

    for feature in feature_rows:
        anchor = str(feature["anchor"])
        trial_id = str(feature["trial_id"])
        for reference in references:
            event_types = sorted(overlap_types.get((reference, anchor, trial_id), set()))
            feature[f"observer_overlap_{reference}"] = bool(event_types)
            feature[f"observer_event_types_{reference}"] = ",".join(event_types)
