from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .analysis_config import AnalysisConfig, load_analysis_config
from .model_dataset import CodedInterval, build_time_mapper, load_run_events

PARTICIPANT_PATTERN = re.compile(r"^(?:sub-)?(?P<participant>P[0-9]+)$", re.IGNORECASE)
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class ParsedCombinedAnnotations:
    movements: tuple[CodedInterval, ...]
    rests: tuple[CodedInterval, ...]
    repairs: tuple[dict[str, Any], ...]
    quarantined: tuple[dict[str, Any], ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _participant_label(source: Path) -> str:
    match = PARTICIPANT_PATTERN.fullmatch(source.stem.strip())
    if match is None:
        raise ValueError(
            f"참가자 CSV 파일명은 P001.csv 또는 sub-P001.csv 형식이어야 합니다: {source}"
        )
    return match.group("participant").upper()


def canonical_video_timestamp(value: str) -> tuple[str, float, str | None]:
    text = value.strip()
    parts = text.split(":")
    repair: str | None = None
    if len(parts) == 2:
        parts.append("000")
        repair = "missing_milliseconds_assumed_zero"
    if len(parts) != 3 or any(not part.isdigit() for part in parts):
        raise ValueError(f"MM:SS:MS 형식이 아닙니다: {value!r}")

    minutes, seconds, milliseconds = (int(part) for part in parts)
    if seconds > 59 or milliseconds > 999:
        raise ValueError(f"MM:SS:MS 범위를 벗어났습니다: {value!r}")
    canonical = f"{minutes:02d}:{seconds:02d}:{milliseconds:03d}"
    seconds_value = minutes * 60.0 + seconds + milliseconds / 1000.0
    if canonical != text and repair is None:
        repair = "canonical_zero_padding"
    return canonical, seconds_value, repair


def _parse_pair(
    *,
    row_number: int,
    kind: str,
    start_text: str,
    end_text: str,
    repairs: list[dict[str, Any]],
    quarantined: list[dict[str, Any]],
) -> CodedInterval | None:
    start_text = start_text.strip()
    end_text = end_text.strip()
    if not start_text and not end_text:
        return None
    if not start_text or not end_text:
        quarantined.append(
            {
                "source_row": row_number,
                "kind": kind,
                "code": "incomplete_interval",
                "start": start_text,
                "end": end_text,
            }
        )
        return None
    try:
        start, start_sec, start_repair = canonical_video_timestamp(start_text)
        end, end_sec, end_repair = canonical_video_timestamp(end_text)
    except ValueError as error:
        quarantined.append(
            {
                "source_row": row_number,
                "kind": kind,
                "code": "invalid_timestamp",
                "start": start_text,
                "end": end_text,
                "detail": str(error),
            }
        )
        return None
    for field, original, normalized, repair in (
        ("start", start_text, start, start_repair),
        ("end", end_text, end, end_repair),
    ):
        if repair:
            repairs.append(
                {
                    "source_row": row_number,
                    "kind": kind,
                    "field": field,
                    "code": repair,
                    "original": original,
                    "normalized": normalized,
                }
            )
    if end_sec < start_sec:
        quarantined.append(
            {
                "source_row": row_number,
                "kind": kind,
                "code": "end_before_start",
                "start": start,
                "end": end,
            }
        )
        return None
    return CodedInterval(row_number, start, end, start_sec, end_sec)


def load_combined_annotation_csv(path: str | Path) -> ParsedCombinedAnnotations:
    source = Path(path).expanduser().resolve()
    repairs: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    movements: list[CodedInterval] = []
    rests: list[CodedInterval] = []
    seen: dict[str, set[tuple[float, float]]] = {"movement": set(), "rest": set()}

    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"빈 CSV입니다: {source}")
        header = [value.strip() for value in header]
        if header[:2] != ["start", "end"] or any(header[4:]):
            raise ValueError(
                f"{source}: 첫 두 header는 start,end이고 최대 4열이어야 합니다: {header}"
            )

        for row_number, raw_row in enumerate(reader, start=2):
            row = [value.strip() for value in raw_row]
            if len(row) > 4 and any(row[4:]):
                quarantined.append(
                    {
                        "source_row": row_number,
                        "kind": "row",
                        "code": "unexpected_extra_columns",
                        "values": row[4:],
                    }
                )
            row = (row + [""] * 4)[:4]
            for kind, start_text, end_text, destination in (
                ("movement", row[0], row[1], movements),
                ("rest", row[2], row[3], rests),
            ):
                interval = _parse_pair(
                    row_number=row_number,
                    kind=kind,
                    start_text=start_text,
                    end_text=end_text,
                    repairs=repairs,
                    quarantined=quarantined,
                )
                if interval is None:
                    continue
                key = (interval.start_sec, interval.end_sec)
                if key in seen[kind]:
                    quarantined.append(
                        {
                            "source_row": row_number,
                            "kind": kind,
                            "code": "duplicate_interval",
                            "start": interval.start_text,
                            "end": interval.end_text,
                        }
                    )
                    continue
                seen[kind].add(key)
                destination.append(interval)

    return ParsedCombinedAnnotations(
        movements=tuple(sorted(movements, key=lambda row: (row.start_sec, row.end_sec))),
        rests=tuple(sorted(rests, key=lambda row: (row.start_sec, row.end_sec))),
        repairs=tuple(repairs),
        quarantined=tuple(quarantined),
    )


def _discover_run(config: AnalysisConfig, participant: str) -> tuple[str, str, Path]:
    matches = sorted(
        (config.study.sourcedata_root / f"sub-{participant}").glob("ses-*/eeg/*_events.tsv")
    )
    if len(matches) != 1:
        raise ValueError(
            f"{participant}: task events TSV가 정확히 하나여야 합니다: {[str(p) for p in matches]}"
        )
    events_path = matches[0].resolve()
    session = events_path.parent.parent.name.removeprefix("ses-")
    run_id = events_path.name.removesuffix("_events.tsv")
    return session, run_id, events_path


def _write_intervals(path: Path, intervals: list[CodedInterval]) -> list[dict[str, int]]:
    mappings: list[dict[str, int]] = []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("start", "end"))
        for normalized_row, interval in enumerate(intervals, start=2):
            writer.writerow((interval.start_text, interval.end_text))
            mappings.append({"source_row": interval.source_row, "normalized_row": normalized_row})
    return mappings


def import_combined_annotation_file(
    source_path: str | Path,
    *,
    config: AnalysisConfig,
    version: str,
) -> dict[str, Any]:
    if VERSION_PATTERN.fullmatch(version) is None:
        raise ValueError(f"annotation version 형식이 올바르지 않습니다: {version!r}")
    source = Path(source_path).expanduser().resolve()
    participant = _participant_label(source)
    session, run_id, events_path = _discover_run(config, participant)
    parsed = load_combined_annotation_csv(source)
    run_events = load_run_events(events_path)
    repairs = list(parsed.repairs)
    quarantined = list(parsed.quarantined)

    rests = list(parsed.rests)
    if rests and len(rests) != len(run_events.rest_intervals_xdf):
        for interval in rests:
            quarantined.append(
                {
                    "source_row": interval.source_row,
                    "kind": "rest",
                    "code": "incomplete_rest_anchor_set_not_used",
                    "start": interval.start_text,
                    "end": interval.end_text,
                    "video_rest_count": len(rests),
                    "xdf_rest_count": len(run_events.rest_intervals_xdf),
                }
            )
        rests = []
    mapper = build_time_mapper(rests, run_events)
    block_duration = run_events.block_end_xdf - run_events.block_start_xdf
    movements: list[CodedInterval] = []
    for interval in parsed.movements:
        start_relative = mapper.map(interval.start_sec)
        end_relative = mapper.map(interval.end_sec)
        if start_relative < 0 or end_relative > block_duration:
            quarantined.append(
                {
                    "source_row": interval.source_row,
                    "kind": "movement",
                    "code": "outside_experiment_block",
                    "start": interval.start_text,
                    "end": interval.end_text,
                    "mapped_start_sec": start_relative,
                    "mapped_end_sec": end_relative,
                    "block_duration_sec": block_duration,
                }
            )
            continue
        movements.append(interval)

    destination = (
        config.study.sourcedata_root
        / f"sub-{participant}"
        / f"ses-{session}"
        / "beh"
        / "video_annotations"
        / version
    ).resolve()
    source_copy = destination / f"{run_id}_source_combined.csv"
    movement_path = destination / f"{run_id}_movement.csv"
    rest_path = destination / f"{run_id}_rest.csv"
    report_path = destination / f"{run_id}_annotation_import.json"
    outputs = [source_copy, movement_path, report_path]
    if rests:
        outputs.append(rest_path)
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"기존 영상 주석을 덮어쓰지 않습니다: {[str(p) for p in existing]}")

    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, source_copy)
    movement_mapping = _write_intervals(movement_path, movements)
    rest_mapping = _write_intervals(rest_path, rests) if rests else []
    report = {
        "schema": "brainviz.video_annotation_import.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "participant": participant,
        "session": session,
        "run_id": run_id,
        "annotation_version": version,
        "source": str(source),
        "source_sha256": _sha256(source),
        "preserved_source": str(source_copy),
        "preserved_source_sha256": _sha256(source_copy),
        "time_format_interpretation": "MM:SS:milliseconds; 1-3 digits are literal milliseconds",
        "alignment_method": mapper.method,
        "rest_anchor_policy": (
            "all_supplied_rest_anchors_used"
            if rests
            else "block_start_only; incomplete rest sets are quarantined"
        ),
        "block_duration_sec": block_duration,
        "counts": {
            "movement_imported": len(movements),
            "video_rest_anchors": len(rests),
            "xdf_rest_intervals": len(run_events.rest_intervals_xdf),
            "repairs": len(repairs),
            "quarantined": len(quarantined),
        },
        "repairs": repairs,
        "quarantined": quarantined,
        "row_mapping": {
            "movement": movement_mapping,
            "rest": rest_mapping,
        },
        "outputs": {
            "movement": str(movement_path),
            "rest": str(rest_path) if rests else None,
        },
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="결합형 영상 코딩 CSV를 보존·검증하고 movement/rest 입력으로 분리"
    )
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/analysis.toml"))
    parser.add_argument("--version", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_analysis_config(args.config)
        reports = [
            import_combined_annotation_file(path, config=config, version=args.version)
            for path in args.csv
        ]
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    for report in reports:
        counts = report["counts"]
        print(
            f"{report['participant']}: movement={counts['movement_imported']}, "
            f"rest={counts['video_rest_anchors']}, repairs={counts['repairs']}, "
            f"quarantined={counts['quarantined']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
