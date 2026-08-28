from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyxdf

INSIGHT_CHANNELS = {
    "AF3",
    "T7",
    "Pz",
    "T8",
    "AF4",
}

EPOC_X_CHANNELS = {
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
}

HEADSET_PROFILES = {
    "insight": {
        "display_name": "Emotiv Insight",
        "electrodes": INSIGHT_CHANNELS,
        "allowed_srates": {128.0},
        "preferred_srate": 128.0,
    },
    "epoc-x": {
        "display_name": "Emotiv EPOC X",
        "electrodes": EPOC_X_CHANNELS,
        "allowed_srates": {128.0, 256.0},
        "preferred_srate": 256.0,
    },
}


class StreamSelectionError(ValueError):
    pass


def _scalar(value: Any, default: Any = "") -> Any:
    while isinstance(value, list):
        if not value:
            return default
        value = value[0]
    return value


def stream_info_value(stream: dict[str, Any], key: str, default: Any = "") -> Any:
    return _scalar(stream.get("info", {}).get(key, default), default)


def channel_labels(stream: dict[str, Any]) -> list[str]:
    try:
        channels = stream["info"]["desc"][0]["channels"][0]["channel"]
    except (KeyError, IndexError, TypeError):
        return []
    return [str(_scalar(channel.get("label", ""))) for channel in channels]


def _normalized_labels(labels: list[str] | set[str]) -> set[str]:
    return {label.casefold().replace("_", "").replace("-", "") for label in labels}


def headset_profile_report(
    labels: list[str], requested: str = "auto"
) -> dict[str, Any]:
    if requested not in {"auto", *HEADSET_PROFILES}:
        raise ValueError(f"지원하지 않는 headset profile: {requested}")

    normalized = _normalized_labels(labels)
    detected = "unknown"
    for key, profile in HEADSET_PROFILES.items():
        if _normalized_labels(profile["electrodes"]).issubset(normalized):
            detected = key
            break

    selected = detected if requested == "auto" else requested
    if selected == "unknown":
        return {
            "requested": requested,
            "detected": detected,
            "selected": selected,
            "display_name": "Unknown",
            "expected_electrodes": [],
            "present_electrodes": [],
            "missing_electrodes": [],
            "allowed_srates": [],
            "preferred_srate": None,
        }

    profile = HEADSET_PROFILES[selected]
    expected = set(profile["electrodes"])
    present = {label for label in expected if label.casefold() in {x.casefold() for x in labels}}
    return {
        "requested": requested,
        "detected": detected,
        "selected": selected,
        "display_name": profile["display_name"],
        "expected_electrodes": sorted(expected),
        "present_electrodes": sorted(present),
        "missing_electrodes": sorted(expected - present),
        "allowed_srates": sorted(profile["allowed_srates"]),
        "preferred_srate": profile["preferred_srate"],
    }


def as_2d_array(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 0:
        return array.reshape(0, 0) if array.size == 0 else array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def is_numeric_stream(stream: dict[str, Any]) -> bool:
    array = as_2d_array(stream.get("time_series", []))
    return array.size > 0 and np.issubdtype(array.dtype, np.number)


def summarize_stream(stream: dict[str, Any], index: int) -> dict[str, Any]:
    stamps = np.asarray(stream.get("time_stamps", []), dtype=float)
    series = as_2d_array(stream.get("time_series", []))
    duration = float(stamps[-1] - stamps[0]) if stamps.size > 1 else 0.0
    observed_srate = (stamps.size - 1) / duration if duration > 0 else 0.0
    return {
        "index": index,
        "name": str(stream_info_value(stream, "name")),
        "type": str(stream_info_value(stream, "type")),
        "channel_count_metadata": int(float(stream_info_value(stream, "channel_count", 0))),
        "nominal_srate": float(stream_info_value(stream, "nominal_srate", 0.0)),
        "observed_srate": observed_srate,
        "sample_count": int(series.shape[0]),
        "data_columns": int(series.shape[1]) if series.ndim == 2 else 0,
        "duration_sec": duration,
        "channel_labels": channel_labels(stream),
        "numeric": is_numeric_stream(stream),
    }


def _validate_override(streams: list[dict[str, Any]], index: int, role: str) -> int:
    if not 0 <= index < len(streams):
        raise StreamSelectionError(f"{role} index={index}가 stream 범위를 벗어났습니다.")
    return index


def select_eeg_index(streams: list[dict[str, Any]], override: int | None = None) -> int:
    if override is not None:
        return _validate_override(streams, override, "EEG")

    exact = [
        index
        for index, stream in enumerate(streams)
        if str(stream_info_value(stream, "type")).casefold() == "eeg"
        and is_numeric_stream(stream)
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise StreamSelectionError(
            f"type=EEG인 stream이 {len(exact)}개입니다. --eeg-index를 지정하세요: {exact}"
        )

    named = [
        index
        for index, stream in enumerate(streams)
        if "eeg" in str(stream_info_value(stream, "name")).casefold()
        and is_numeric_stream(stream)
    ]
    if len(named) == 1:
        return named[0]
    raise StreamSelectionError(
        f"EEG stream을 하나로 확정할 수 없습니다. --eeg-index를 지정하세요: {named}"
    )


def select_marker_index(
    streams: list[dict[str, Any]],
    *,
    marker_name: str = "BrainVizMarkers",
    override: int | None = None,
) -> int:
    if override is not None:
        return _validate_override(streams, override, "marker")

    named = [
        index
        for index, stream in enumerate(streams)
        if str(stream_info_value(stream, "name")) == marker_name
    ]
    if len(named) == 1:
        return named[0]
    if len(named) > 1:
        raise StreamSelectionError(
            f"name={marker_name!r}인 stream이 여러 개입니다: {named}"
        )

    typed = [
        index
        for index, stream in enumerate(streams)
        if str(stream_info_value(stream, "type")).casefold() in {"marker", "markers"}
    ]
    if len(typed) == 1:
        return typed[0]
    raise StreamSelectionError(
        f"marker stream을 하나로 확정할 수 없습니다. --marker-index를 지정하세요: {typed}"
    )


def _timing_stats(stamps: np.ndarray, nominal_srate: float) -> dict[str, Any]:
    if stamps.size < 2:
        return {
            "non_monotonic_count": 0,
            "median_interval_sec": None,
            "max_interval_sec": None,
            "gap_count_1_5x": 0,
            "gap_count_over_100ms": 0,
        }
    intervals = np.diff(stamps)
    expected = 1.0 / nominal_srate if nominal_srate > 0 else float(np.median(intervals))
    return {
        "non_monotonic_count": int(np.sum(intervals <= 0)),
        "median_interval_sec": float(np.median(intervals)),
        "interval_mad_sec": float(np.median(np.abs(intervals - np.median(intervals)))),
        "max_interval_sec": float(np.max(intervals)),
        "gap_count_1_5x": int(np.sum(intervals > expected * 1.5)),
        "gap_count_over_100ms": int(np.sum(intervals > 0.1)),
    }


def _channel_index(labels: list[str], target: str) -> int | None:
    normalized = {label.casefold().replace("_", ""): index for index, label in enumerate(labels)}
    return normalized.get(target.casefold().replace("_", ""))


def analyze_eeg_stream(stream: dict[str, Any]) -> dict[str, Any]:
    stamps = np.asarray(stream["time_stamps"], dtype=float)
    series = as_2d_array(stream["time_series"])
    labels = channel_labels(stream)
    nominal_srate = float(stream_info_value(stream, "nominal_srate", 0.0))
    result: dict[str, Any] = {
        **_timing_stats(stamps, nominal_srate),
    }

    interpolate_index = _channel_index(labels, "Interpolate")
    if interpolate_index is not None and interpolate_index < series.shape[1]:
        values = np.asarray(series[:, interpolate_index], dtype=float)
        nonzero = int(np.sum(np.nan_to_num(values) != 0))
        result["interpolated_sample_count"] = nonzero
        result["interpolated_sample_fraction"] = nonzero / len(values) if len(values) else 0.0
    else:
        result["interpolated_sample_count"] = None
        result["interpolated_sample_fraction"] = None

    timestamp_index = _channel_index(labels, "Timestamp")
    if timestamp_index is not None and timestamp_index < series.shape[1]:
        payload = np.asarray(series[:, timestamp_index], dtype=float)
        valid = np.isfinite(payload) & np.isfinite(stamps)
        if np.any(valid):
            offset = stamps[valid] - payload[valid]
            median_offset = float(np.median(offset))
            residual_ms = (offset - median_offset) * 1000.0
            result["payload_timestamp_diagnostic"] = {
                "xdf_minus_payload_median_sec": median_offset,
                "residual_std_ms": float(np.std(residual_ms)),
                "residual_p01_ms": float(np.percentile(residual_ms, 1)),
                "residual_p99_ms": float(np.percentile(residual_ms, 99)),
                "note": "diagnostic only; do not align streams with this payload column",
            }
    return result


def _marker_value(value: Any) -> str:
    value = _scalar(value, "")
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def parse_marker(value: str) -> tuple[str, dict[str, Any] | None]:
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value.split("|", 1)[0].strip() or "UNKNOWN", None
    if isinstance(parsed, dict):
        return str(parsed.get("code", "UNKNOWN")), parsed
    return "UNKNOWN", None


def analyze_marker_stream(stream: dict[str, Any]) -> dict[str, Any]:
    stamps = np.asarray(stream["time_stamps"], dtype=float)
    series = as_2d_array(stream["time_series"])
    values = [_marker_value(row[0]) for row in series]
    parsed = [parse_marker(value) for value in values]
    codes = [code for code, _ in parsed]
    json_count = sum(payload is not None for _, payload in parsed)
    return {
        **_timing_stats(stamps, 0.0),
        "marker_count": len(values),
        "code_counts": dict(sorted(Counter(codes).items())),
        "json_marker_count": json_count,
        "json_marker_fraction": json_count / len(values) if values else 0.0,
        "first_code": codes[0] if codes else None,
        "last_code": codes[-1] if codes else None,
    }


def nearest_sample_offsets(reference: np.ndarray, events: np.ndarray) -> np.ndarray:
    if reference.size == 0 or events.size == 0:
        return np.asarray([], dtype=float)
    positions = np.searchsorted(reference, events)
    right = np.clip(positions, 0, reference.size - 1)
    left = np.clip(positions - 1, 0, reference.size - 1)
    return np.minimum(np.abs(events - reference[left]), np.abs(reference[right] - events))


def analyze_alignment(
    eeg_stream: dict[str, Any], marker_stream: dict[str, Any]
) -> dict[str, Any]:
    eeg = np.asarray(eeg_stream["time_stamps"], dtype=float)
    markers = np.asarray(marker_stream["time_stamps"], dtype=float)
    offsets = nearest_sample_offsets(eeg, markers)
    outside = int(np.sum((markers < eeg[0]) | (markers > eeg[-1]))) if eeg.size else len(markers)
    overlap_start = max(eeg[0], markers[0]) if eeg.size and markers.size else math.nan
    overlap_end = min(eeg[-1], markers[-1]) if eeg.size and markers.size else math.nan
    return {
        "marker_outside_eeg_count": outside,
        "overlap_duration_sec": max(0.0, float(overlap_end - overlap_start))
        if math.isfinite(overlap_start) and math.isfinite(overlap_end)
        else 0.0,
        "nearest_eeg_sample_offset_median_ms": float(np.median(offsets) * 1000.0)
        if offsets.size
        else None,
        "nearest_eeg_sample_offset_p99_ms": float(np.percentile(offsets, 99) * 1000.0)
        if offsets.size
        else None,
        "nearest_eeg_sample_offset_max_ms": float(np.max(offsets) * 1000.0)
        if offsets.size
        else None,
    }


def _protocol_requirements(protocol: str) -> set[str]:
    if protocol == "experiment":
        return {"RUN_START", "TARGET_ONSET", "RUN_END"}
    if protocol == "timing":
        return {"RUN_START", "TIMING_FLASH_ON", "TIMING_FLASH_OFF", "RUN_END"}
    return set()


def _decision(
    *,
    stream_summary: dict[str, Any],
    eeg_qc: dict[str, Any],
    marker_qc: dict[str, Any],
    alignment: dict[str, Any],
    headset: dict[str, Any],
    require_srate: float | None,
    protocol: str,
) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []
    nominal_srate = float(stream_summary["nominal_srate"])

    if eeg_qc["non_monotonic_count"]:
        failures.append("EEG timestamp가 단조 증가하지 않음")
    if marker_qc["non_monotonic_count"]:
        failures.append("marker timestamp가 단조 증가하지 않음")
    if marker_qc["marker_count"] == 0:
        failures.append("marker가 없음")
    if alignment["marker_outside_eeg_count"]:
        failures.append("EEG 기록 구간 밖 marker가 있음")
    if alignment["overlap_duration_sec"] <= 0:
        failures.append("EEG와 marker stream 구간이 겹치지 않음")
    if eeg_qc["gap_count_over_100ms"]:
        failures.append("EEG에 100 ms 초과 timestamp gap이 있음")

    if headset["selected"] == "unknown":
        warnings.append("채널명으로 Emotiv headset profile을 판별하지 못함")
    elif headset["missing_electrodes"]:
        failures.append(
            f"{headset['display_name']} 필수 전극 채널 누락: "
            f"{headset['missing_electrodes']}"
        )

    if require_srate is not None and not math.isclose(
        nominal_srate, require_srate, rel_tol=0.001, abs_tol=0.01
    ):
        failures.append(f"EEG nominal rate가 요구값 {require_srate:g} Hz가 아님")
    elif headset["selected"] != "unknown" and nominal_srate not in headset["allowed_srates"]:
        failures.append(
            f"{headset['display_name']} 예상 sampling rate가 아님: {nominal_srate:g} Hz"
        )
    elif headset["selected"] == "epoc-x" and not math.isclose(
        nominal_srate, headset["preferred_srate"], rel_tol=0.001, abs_tol=0.01
    ):
        warnings.append("EPOC X가 128 Hz임; 본 실험에서는 256 Hz 수집 권장")
    elif headset["selected"] == "unknown" and nominal_srate not in {128.0, 256.0}:
        warnings.append(f"예상하지 않은 EEG nominal rate: {nominal_srate:g} Hz")

    fraction = eeg_qc.get("interpolated_sample_fraction")
    if fraction is None:
        warnings.append("Interpolate 채널을 찾지 못함")
    elif fraction > 0.01:
        warnings.append(f"interpolated sample 비율이 1% 초과: {fraction:.3%}")

    code_counts = marker_qc["code_counts"]
    missing_codes = sorted(
        code
        for code in _protocol_requirements(protocol)
        if code_counts.get(code, 0) == 0
    )
    if missing_codes:
        failures.append(f"{protocol} 필수 marker 누락: {missing_codes}")

    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {"status": status, "failures": failures, "warnings": warnings}


def inspect_xdf(
    path: str | Path,
    *,
    eeg_index: int | None = None,
    marker_index: int | None = None,
    marker_name: str = "BrainVizMarkers",
    headset: str = "auto",
    require_srate: float | None = None,
    protocol: str = "none",
) -> dict[str, Any]:
    xdf_path = Path(path).expanduser().resolve()
    streams, _header = pyxdf.load_xdf(
        str(xdf_path),
        synchronize_clocks=True,
        dejitter_timestamps=True,
        verbose=False,
    )
    summaries = [summarize_stream(stream, index) for index, stream in enumerate(streams)]
    selected_eeg = select_eeg_index(streams, eeg_index)
    selected_marker = select_marker_index(
        streams, marker_name=marker_name, override=marker_index
    )
    eeg_qc = analyze_eeg_stream(streams[selected_eeg])
    headset_qc = headset_profile_report(
        summaries[selected_eeg]["channel_labels"], requested=headset
    )
    marker_qc = analyze_marker_stream(streams[selected_marker])
    alignment = analyze_alignment(streams[selected_eeg], streams[selected_marker])
    decision = _decision(
        stream_summary=summaries[selected_eeg],
        eeg_qc=eeg_qc,
        marker_qc=marker_qc,
        alignment=alignment,
        headset=headset_qc,
        require_srate=require_srate,
        protocol=protocol,
    )
    return {
        "schema": "brainviz.xdf_qc.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "file": str(xdf_path),
        "file_size_bytes": xdf_path.stat().st_size,
        "pyxdf_options": {"synchronize_clocks": True, "dejitter_timestamps": True},
        "streams": summaries,
        "selected": {"eeg_index": selected_eeg, "marker_index": selected_marker},
        "headset": headset_qc,
        "eeg_qc": eeg_qc,
        "marker_qc": marker_qc,
        "alignment": alignment,
        "decision": decision,
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"XDF: {report['file']}")
    print("Streams:")
    for stream in report["streams"]:
        selected = []
        if stream["index"] == report["selected"]["eeg_index"]:
            selected.append("EEG")
        if stream["index"] == report["selected"]["marker_index"]:
            selected.append("MARKER")
        role = f" [{' / '.join(selected)}]" if selected else ""
        print(
            f"  {stream['index']}: {stream['name']} / {stream['type']} "
            f"shape={stream['sample_count']}x{stream['data_columns']} "
            f"nominal={stream['nominal_srate']:g}Hz{role}"
        )
    headset = report["headset"]
    print(
        f"Headset: {headset['display_name']} "
        f"(selected={headset['selected']}, detected={headset['detected']})"
    )
    if headset["expected_electrodes"]:
        print("Electrodes:", headset["present_electrodes"])
    print("Marker counts:", report["marker_qc"]["code_counts"])
    print("Alignment:", report["alignment"])
    decision = report["decision"]
    print(f"Decision: {decision['status']}")
    for failure in decision["failures"]:
        print(f"  FAIL: {failure}")
    for warning in decision["warnings"]:
        print(f"  WARN: {warning}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Emotiv/LSL XDF stream 및 timing QC")
    parser.add_argument("xdf", type=Path)
    parser.add_argument("--eeg-index", type=int)
    parser.add_argument("--marker-index", type=int)
    parser.add_argument("--marker-name", default="BrainVizMarkers")
    parser.add_argument(
        "--headset",
        choices=["auto", "insight", "epoc-x"],
        default="auto",
        help="채널/샘플링 검사에 사용할 headset profile (기본: auto)",
    )
    parser.add_argument("--require-srate", type=float)
    parser.add_argument("--protocol", choices=["none", "experiment", "timing"], default="none")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--json", action="store_true", help="stdout에 전체 JSON 출력")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = inspect_xdf(
        args.xdf,
        eeg_index=args.eeg_index,
        marker_index=args.marker_index,
        marker_name=args.marker_name,
        headset=args.headset,
        require_srate=args.require_srate,
        protocol=args.protocol,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
    return 2 if report["decision"]["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
