from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .analysis_config import AnalysisConfig, load_analysis_config
from .cohort import discover_feature_files

TIMESTAMP_PATTERN = re.compile(
    r"^(?P<minutes>[0-9]+):(?P<seconds>[0-5][0-9]):(?P<milliseconds>[0-9]{1,3})$"
)
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class CodedInterval:
    source_row: int
    start_text: str
    end_text: str
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


@dataclass(frozen=True)
class RunEvents:
    block_start_xdf: float
    block_end_xdf: float
    rest_intervals_xdf: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class TimeMapper:
    method: str
    anchors: tuple[tuple[float, float], ...]

    def map(self, video_sec: float) -> float:
        if self.method == "identity_block_start":
            return video_sec
        x_values = [point[0] for point in self.anchors]
        right = bisect.bisect_right(x_values, video_sec)
        if right == 0:
            left_index, right_index = 0, 1
        elif right >= len(self.anchors):
            left_index, right_index = len(self.anchors) - 2, len(self.anchors) - 1
        else:
            left_index, right_index = right - 1, right
        x0, y0 = self.anchors[left_index]
        x1, y1 = self.anchors[right_index]
        fraction = (video_sec - x0) / (x1 - x0)
        return y0 + fraction * (y1 - y0)

    @property
    def segment_rates(self) -> tuple[float, ...]:
        if self.method == "identity_block_start":
            return (1.0,)
        return tuple(
            (y1 - y0) / (x1 - x0)
            for (x0, y0), (x1, y1) in zip(self.anchors, self.anchors[1:], strict=False)
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_video_timestamp(value: str) -> float:
    text = value.strip()
    match = TIMESTAMP_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"영상 시각은 MM:SS:MS 형식이어야 합니다: {value!r} (예: 01:08:250)")
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    milliseconds = int(match.group("milliseconds"))
    return minutes * 60.0 + seconds + milliseconds / 1000.0


def load_interval_csv(path: str | Path) -> list[CodedInterval]:
    source = Path(path).expanduser().resolve()
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = [field.strip() for field in (reader.fieldnames or [])]
        if fields != ["start", "end"]:
            raise ValueError(f"{source}: CSV header는 정확히 start,end여야 합니다: {fields}")
        intervals: list[CodedInterval] = []
        seen: set[tuple[str, str]] = set()
        for row_number, row in enumerate(reader, start=2):
            start_text = (row.get("start") or "").strip()
            end_text = (row.get("end") or "").strip()
            if not start_text or not end_text:
                raise ValueError(f"{source}:{row_number}: start/end가 비어 있습니다.")
            key = (start_text, end_text)
            if key in seen:
                raise ValueError(f"{source}:{row_number}: 중복 구간입니다: {key}")
            seen.add(key)
            start_sec = parse_video_timestamp(start_text)
            end_sec = parse_video_timestamp(end_text)
            if end_sec < start_sec:
                raise ValueError(f"{source}:{row_number}: end가 start보다 빠릅니다: {key}")
            intervals.append(
                CodedInterval(
                    source_row=row_number,
                    start_text=start_text,
                    end_text=end_text,
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            )
    return sorted(intervals, key=lambda item: (item.start_sec, item.end_sec))


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def load_run_events(path: str | Path) -> RunEvents:
    source = Path(path).expanduser().resolve()
    rows = _read_tsv(source)

    def stamps(code: str) -> list[float]:
        return [
            float(row["lsl_time"])
            for row in rows
            if row.get("trial_type") == code and row.get("lsl_time")
        ]

    block_starts = stamps("BLOCK_START")
    block_ends = stamps("BLOCK_END")
    if len(block_starts) != 1 or len(block_ends) != 1:
        raise ValueError(
            f"{source}: BLOCK_START/BLOCK_END가 각각 하나여야 합니다: "
            f"{len(block_starts)}/{len(block_ends)}"
        )
    if block_ends[0] <= block_starts[0]:
        raise ValueError(f"{source}: BLOCK_END가 BLOCK_START보다 빠릅니다.")

    rest_starts = stamps("REST_START")
    rest_ends = stamps("REST_END")
    if len(rest_starts) != len(rest_ends):
        raise ValueError(
            f"{source}: REST_START/REST_END 수가 다릅니다: {len(rest_starts)}/{len(rest_ends)}"
        )
    rests: list[tuple[float, float]] = []
    for index, (start, end) in enumerate(zip(rest_starts, rest_ends, strict=True), start=1):
        if end <= start:
            raise ValueError(f"{source}: {index}번째 REST_END가 시작보다 빠릅니다.")
        rests.append((start, end))
    return RunEvents(
        block_start_xdf=block_starts[0],
        block_end_xdf=block_ends[0],
        rest_intervals_xdf=tuple(rests),
    )


def build_time_mapper(coded_rests: list[CodedInterval], run_events: RunEvents) -> TimeMapper:
    if not coded_rests:
        return TimeMapper(method="identity_block_start", anchors=((0.0, 0.0),))
    if len(coded_rests) != len(run_events.rest_intervals_xdf):
        raise ValueError(
            "영상 rest CSV와 XDF REST marker 수가 다릅니다: "
            f"{len(coded_rests)}/{len(run_events.rest_intervals_xdf)}"
        )

    anchors: list[tuple[float, float]] = [(0.0, 0.0)]
    for coded, (xdf_start, xdf_end) in zip(coded_rests, run_events.rest_intervals_xdf, strict=True):
        anchors.extend(
            (
                (coded.start_sec, xdf_start - run_events.block_start_xdf),
                (coded.end_sec, xdf_end - run_events.block_start_xdf),
            )
        )
    if any(
        current[0] <= previous[0] or current[1] <= previous[1]
        for previous, current in zip(anchors, anchors[1:], strict=False)
    ):
        raise ValueError(
            "영상/XDF rest anchor가 단조 증가하지 않습니다. 같은 연속 시간축인지 확인하세요."
        )
    return TimeMapper(method="piecewise_rest_anchors", anchors=tuple(anchors))


def _find_unique(path_candidates: tuple[Path, ...], label: str) -> Path | None:
    matches = [path for path in path_candidates if path.is_file()]
    if len(matches) > 1:
        raise ValueError(f"{label} 파일이 여러 개입니다: {[str(path) for path in matches]}")
    return matches[0] if matches else None


def _annotation_paths(
    *, config: AnalysisConfig, participant: str, session: str, run_id: str, version: str
) -> tuple[Path, Path | None]:
    root = (
        config.study.sourcedata_root
        / f"sub-{participant}"
        / f"ses-{session}"
        / "beh"
        / "video_annotations"
        / version
    )
    movement = _find_unique(
        (
            root / f"{run_id}_movement.csv",
            root / f"{run_id}_desc-movement_intervals.csv",
        ),
        f"{run_id} movement",
    )
    if movement is None:
        raise FileNotFoundError(
            f"{run_id} movement CSV가 없습니다: {root / f'{run_id}_movement.csv'}"
        )
    rest = _find_unique(
        (
            root / f"{run_id}_rest.csv",
            root / f"{run_id}_desc-rest_intervals.csv",
        ),
        f"{run_id} rest",
    )
    return movement, rest


def _overlap_seconds(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _condition_lookup(config: AnalysisConfig) -> dict[str, Any]:
    return {definition.name: definition for definition in config.conditions}


def annotate_feature_rows(
    feature_rows: list[dict[str, str]],
    *,
    movements_xdf: list[tuple[CodedInterval, float, float]],
    rest_intervals_xdf: tuple[tuple[float, float], ...],
    config: AnalysisConfig,
) -> list[dict[str, Any]]:
    definitions = _condition_lookup(config)
    output: list[dict[str, Any]] = []
    padding_before = (
        config.observer_annotations.pre_padding_sec
        + config.observer_annotations.alignment_uncertainty_sec
    )
    padding_after = (
        config.observer_annotations.post_padding_sec
        + config.observer_annotations.alignment_uncertainty_sec
    )

    for feature in feature_rows:
        feature = {
            key: value
            for key, value in feature.items()
            if not key.startswith("observer_overlap_")
            and not key.startswith("observer_event_types_")
        }
        condition = feature.get("condition", "")
        definition = definitions.get(condition)
        if definition is None:
            raise ValueError(f"알 수 없는 condition입니다: {condition}")
        epoch_start = float(feature["lsl_time"]) + config.epochs.tmin_sec
        epoch_end = float(feature["lsl_time"]) + config.epochs.tmax_sec
        movement_hits: list[int] = []
        movement_overlap_sec = 0.0
        for coded, start_xdf, end_xdf in movements_xdf:
            overlap = _overlap_seconds(
                epoch_start,
                epoch_end,
                start_xdf - padding_before,
                end_xdf + padding_after,
            )
            if overlap > 0:
                movement_hits.append(coded.source_row)
                movement_overlap_sec += overlap
        rest_hits = [
            index
            for index, (start, end) in enumerate(rest_intervals_xdf, start=1)
            if _overlap_seconds(epoch_start, epoch_end, start, end) > 0
        ]

        automatic_retained = feature.get("retained", "").casefold() == "true"
        exclusion_reasons: list[str] = []
        if not automatic_retained:
            reason = feature.get("rejection_reason", "") or "rejected"
            exclusion_reasons.append(f"automatic_qc:{reason.replace('|', '+')}")
        if movement_hits:
            exclusion_reasons.append("video_movement")
        if rest_hits:
            exclusion_reasons.append("rest_interval")

        output.append(
            {
                **feature,
                "semantic_fit": definition.semantic_fit,
                "grammar": definition.grammar,
                "semantic_fit_low": int(definition.semantic_fit == "low"),
                "grammar_violation": int(definition.grammar == "violation"),
                "epoch_start_xdf": epoch_start,
                "epoch_end_xdf": epoch_end,
                "automatic_qc_retained": automatic_retained,
                "movement_overlap": bool(movement_hits),
                "movement_source_rows": ",".join(str(row) for row in movement_hits),
                "movement_overlap_sec": movement_overlap_sec,
                "rest_overlap": bool(rest_hits),
                "rest_interval_indices": ",".join(str(row) for row in rest_hits),
                "model_eligible": not exclusion_reasons,
                "model_exclusion_reason": "|".join(exclusion_reasons),
            }
        )
    return output


def _participant_from_label(value: str) -> str:
    label = value.strip()
    return label[4:] if label.casefold().startswith("sub-") else label


def _version(value: str, label: str) -> str:
    if VERSION_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} 형식이 올바르지 않습니다: {value!r}")
    return value


def _source_identity(feature_rows: list[dict[str, str]], source: Path) -> tuple[str, str, str]:
    participants = {row.get("participant", "") for row in feature_rows}
    run_ids = {row.get("run_id", "") for row in feature_rows}
    if len(participants) != 1 or len(run_ids) != 1:
        raise ValueError(f"{source}: participant/run_id가 하나가 아닙니다.")
    participant = participants.pop()
    run_id = run_ids.pop()
    match = re.fullmatch(
        r"sub-[A-Za-z0-9]+_ses-(?P<session>[A-Za-z0-9]+)_task-[A-Za-z0-9]+_run-[0-9]+",
        run_id,
    )
    if not participant or match is None:
        raise ValueError(f"{source}: participant/run_id 형식이 올바르지 않습니다.")
    return participant, match.group("session"), run_id


def _events_path(config: AnalysisConfig, participant: str, session: str, run_id: str) -> Path:
    return (
        config.study.sourcedata_root
        / f"sub-{participant}"
        / f"ses-{session}"
        / "eeg"
        / f"{run_id}_events.tsv"
    )


def _interval_rows(
    *,
    participant: str,
    run_id: str,
    movement_source: Path,
    rest_source: Path | None,
    movements: list[CodedInterval],
    coded_rests: list[CodedInterval],
    mapper: TimeMapper,
    run_events: RunEvents,
) -> tuple[list[dict[str, Any]], list[tuple[CodedInterval, float, float]]]:
    rows: list[dict[str, Any]] = []
    aligned_movements: list[tuple[CodedInterval, float, float]] = []

    def add_rows(intervals: list[CodedInterval], event_type: str, source: Path) -> None:
        for interval in intervals:
            start_relative = mapper.map(interval.start_sec)
            end_relative = mapper.map(interval.end_sec)
            start_xdf = run_events.block_start_xdf + start_relative
            end_xdf = run_events.block_start_xdf + end_relative
            if start_xdf < run_events.block_start_xdf or end_xdf > run_events.block_end_xdf:
                raise ValueError(
                    f"{source}:{interval.source_row}: 구간이 BLOCK_START/BLOCK_END 밖입니다."
                )
            rows.append(
                {
                    "participant": participant,
                    "run_id": run_id,
                    "event_type": event_type,
                    "source_file": str(source),
                    "source_row": interval.source_row,
                    "start_text": interval.start_text,
                    "end_text": interval.end_text,
                    "video_start_sec": interval.start_sec,
                    "video_end_sec": interval.end_sec,
                    "onset_from_block_start_sec": start_relative,
                    "duration_sec": end_relative - start_relative,
                    "xdf_start": start_xdf,
                    "xdf_end": end_xdf,
                    "alignment_method": mapper.method,
                }
            )
            if event_type == "movement":
                aligned_movements.append((interval, start_xdf, end_xdf))

    add_rows(movements, "movement", movement_source)
    if rest_source is not None:
        add_rows(coded_rests, "video_rest_anchor", rest_source)
    return rows, aligned_movements


def build_model_dataset(
    *,
    config: AnalysisConfig,
    annotation_version: str,
    analysis_id: str,
    output_root: str | Path,
    requested_participants: tuple[str, ...] = (),
) -> dict[str, Any]:
    annotation_version = _version(annotation_version, "annotation version")
    analysis_id = _version(analysis_id, "analysis id")
    destination = Path(output_root).expanduser().resolve() / analysis_id
    if destination.exists():
        raise FileExistsError(f"기존 분석 결과를 덮어쓰지 않습니다: {destination}")

    requested = {_participant_from_label(value) for value in requested_participants}
    feature_files = discover_feature_files(config.study.derivatives_root)
    available: dict[str, Path] = {}
    identities: dict[Path, tuple[str, str, str]] = {}
    cached_features: dict[Path, list[dict[str, str]]] = {}
    for feature_path in feature_files:
        rows = _read_tsv(feature_path)
        identity = _source_identity(rows, feature_path)
        participant = identity[0]
        if participant in available:
            raise ValueError(f"{participant} feature 파일이 여러 개입니다.")
        available[participant] = feature_path
        identities[feature_path] = identity
        cached_features[feature_path] = rows

    selected = sorted(requested or set(available))
    missing_eeg = sorted(set(selected) - set(available))
    included = [participant for participant in selected if participant in available]
    if not included:
        raise FileNotFoundError("요청한 참가자의 trial feature 파일이 없습니다.")

    all_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    alignment_reports: list[dict[str, Any]] = []
    for participant in included:
        feature_path = available[participant]
        feature_rows = cached_features[feature_path]
        _, session, run_id = identities[feature_path]
        events_path = _events_path(config, participant, session, run_id)
        if not events_path.is_file():
            raise FileNotFoundError(events_path)
        movement_path, rest_path = _annotation_paths(
            config=config,
            participant=participant,
            session=session,
            run_id=run_id,
            version=annotation_version,
        )
        movements = load_interval_csv(movement_path)
        coded_rests = load_interval_csv(rest_path) if rest_path else []
        run_events = load_run_events(events_path)
        mapper = build_time_mapper(coded_rests, run_events)
        normalized, aligned_movements = _interval_rows(
            participant=participant,
            run_id=run_id,
            movement_source=movement_path,
            rest_source=rest_path,
            movements=movements,
            coded_rests=coded_rests,
            mapper=mapper,
            run_events=run_events,
        )
        interval_rows.extend(normalized)
        all_rows.extend(
            annotate_feature_rows(
                feature_rows,
                movements_xdf=aligned_movements,
                rest_intervals_xdf=run_events.rest_intervals_xdf,
                config=config,
            )
        )
        run_sources = [
            ("trial_features", feature_path),
            ("task_events", events_path),
            ("movement_csv", movement_path),
        ]
        if rest_path is not None:
            run_sources.append(("rest_csv", rest_path))
        sources.extend(
            {
                "kind": kind,
                "path": str(path),
                "sha256": _sha256(path),
            }
            for kind, path in run_sources
        )
        alignment_reports.append(
            {
                "participant": participant,
                "run_id": run_id,
                "reference": "BLOCK_START",
                "block_start_xdf": run_events.block_start_xdf,
                "method": mapper.method,
                "anchors": [
                    {"video_sec": video, "xdf_relative_sec": xdf} for video, xdf in mapper.anchors
                ],
                "segment_rates": list(mapper.segment_rates),
                "movement_interval_count": len(movements),
                "video_rest_anchor_count": len(coded_rests),
                "xdf_rest_interval_count": len(run_events.rest_intervals_xdf),
            }
        )

    if not all_rows:
        raise ValueError("model dataset에 쓸 epoch가 없습니다.")
    eligible_rows = [row for row in all_rows if row["model_eligible"]]
    if not eligible_rows:
        raise ValueError("자동 QC와 움직임 제외 후 학습 가능한 epoch가 없습니다.")

    retention_rows: list[dict[str, Any]] = []
    for participant in included:
        participant_rows = [row for row in all_rows if row["participant"] == participant]
        for anchor, window, condition in sorted(
            {(row["anchor"], row["window"], row["condition"]) for row in participant_rows}
        ):
            rows = [
                row
                for row in participant_rows
                if row["anchor"] == anchor
                and row["window"] == window
                and row["condition"] == condition
            ]
            retention_rows.append(
                {
                    "participant": participant,
                    "anchor": anchor,
                    "window": window,
                    "condition": condition,
                    "total_epochs": len(rows),
                    "automatic_qc_retained": sum(
                        bool(row["automatic_qc_retained"]) for row in rows
                    ),
                    "movement_overlap": sum(bool(row["movement_overlap"]) for row in rows),
                    "model_eligible": sum(bool(row["model_eligible"]) for row in rows),
                }
            )

    destination.mkdir(parents=True)
    all_path = destination / "all_epochs_with_qc.tsv"
    eligible_path = destination / "model_ready_epochs.tsv"
    interval_path = destination / "aligned_video_intervals.tsv"
    retention_path = destination / "participant_retention.tsv"
    manifest_path = destination / "manifest.json"
    all_fields = list(all_rows[0])
    _write_tsv(all_path, all_rows, all_fields)
    _write_tsv(eligible_path, eligible_rows, all_fields)
    _write_tsv(
        interval_path,
        interval_rows,
        [
            "participant",
            "run_id",
            "event_type",
            "source_file",
            "source_row",
            "start_text",
            "end_text",
            "video_start_sec",
            "video_end_sec",
            "onset_from_block_start_sec",
            "duration_sec",
            "xdf_start",
            "xdf_end",
            "alignment_method",
        ],
    )
    _write_tsv(retention_path, retention_rows, list(retention_rows[0]))

    exclusions = Counter(
        reason
        for row in all_rows
        for reason in str(row["model_exclusion_reason"]).split("|")
        if reason
    )
    report = {
        "schema": "brainviz.model_ready_dataset.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "analysis_id": analysis_id,
        "annotation_version": annotation_version,
        "analysis_config": str(config.path),
        "participants": included,
        "requested_participants": selected,
        "missing_eeg_participants": missing_eeg,
        "time_reference": "BLOCK_START",
        "input_rows": len(all_rows),
        "model_ready_rows": len(eligible_rows),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "observer_padding": {
            "pre_sec": config.observer_annotations.pre_padding_sec,
            "post_sec": config.observer_annotations.post_padding_sec,
            "alignment_uncertainty_sec": (config.observer_annotations.alignment_uncertainty_sec),
        },
        "sources": sources,
        "alignment": alignment_reports,
        "outputs": {
            "all_epochs_with_qc": str(all_path),
            "model_ready_epochs": str(eligible_path),
            "aligned_video_intervals": str(interval_path),
            "participant_retention": str(retention_path),
        },
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="영상 움직임 CSV를 정렬하고 학습용 EEG epoch 표를 생성"
    )
    parser.add_argument("--config", type=Path, default=Path("config/analysis.toml"))
    parser.add_argument("--annotation-version", required=True)
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derivatives/model-ready"),
    )
    parser.add_argument(
        "--participant",
        action="append",
        default=[],
        help="대상 participant; 여러 번 지정 가능 (예: P001)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_analysis_config(args.config)
        report = build_model_dataset(
            config=config,
            annotation_version=args.annotation_version,
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            requested_participants=tuple(args.participant),
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"participants: {report['participants']}")
    if report["missing_eeg_participants"]:
        print(f"missing EEG: {report['missing_eeg_participants']}")
    print(report["outputs"]["model_ready_epochs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
