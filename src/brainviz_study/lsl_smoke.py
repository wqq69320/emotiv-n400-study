from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .events import EventCode, MarkerOutlet
from .labrecorder import LabRecorderController
from .xdf_qc import EPOC_X_CHANNELS, inspect_xdf, print_report

EPOC_ELECTRODES = (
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
SYNTHETIC_CHANNELS = (
    "Timestamp",
    "Counter",
    "Interpolate",
    *EPOC_ELECTRODES,
    "HardwareMarker",
    "Markers",
)

if set(EPOC_ELECTRODES) != EPOC_X_CHANNELS:
    raise RuntimeError("합성 EPOC 채널 정의가 QC 채널 정의와 다릅니다.")


def synthetic_sample(timestamp: float, sample_index: int, srate: float) -> list[float]:
    electrodes = [
        20.0 * math.sin(2.0 * math.pi * (8.0 + channel / 4.0) * sample_index / srate)
        for channel in range(len(EPOC_ELECTRODES))
    ]
    return [timestamp, float(sample_index % 128), 0.0, *electrodes, 0.0, 0.0]


def _build_eeg_outlet(*, run_id: str, srate: float) -> Any:
    try:
        from pylsl import StreamInfo, StreamOutlet
    except ImportError as error:
        raise RuntimeError("pylsl이 필요합니다. scripts/psychopy-python으로 실행하세요.") from error

    info = StreamInfo(
        name="BrainVizSyntheticEEG",
        type="EEG",
        channel_count=len(SYNTHETIC_CHANNELS),
        nominal_srate=srate,
        channel_format="double64",
        source_id=f"brainviz-synthetic-eeg-{run_id}",
    )
    channels = info.desc().append_child("channels")
    for label in SYNTHETIC_CHANNELS:
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("type", "EEG" if label in EPOC_ELECTRODES else "Aux")
        channel.append_child_value("unit", "microvolts" if label in EPOC_ELECTRODES else "")
    info.desc().append_child_value("manufacturer", "BrainViz synthetic smoke test")
    return StreamOutlet(info, chunk_size=1, max_buffered=60)


def run_smoke_test(
    output: Path,
    *,
    host: str,
    port: int,
    duration_sec: float,
    srate: float = 256.0,
) -> dict[str, Any]:
    try:
        from pylsl import local_clock
    except ImportError as error:
        raise RuntimeError("pylsl이 필요합니다. scripts/psychopy-python으로 실행하세요.") from error

    destination = output.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"기존 XDF를 덮어쓰지 않습니다: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    run_id = f"smoke-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    eeg_outlet = _build_eeg_outlet(run_id=run_id, srate=srate)
    marker = MarkerOutlet(
        run_id=run_id,
        stream_name="BrainVizSmokeMarkers",
        source_id="brainviz-smoke-marker-v1",
    )
    controller = LabRecorderController(host, port)
    if not controller.is_available():
        raise RuntimeError(f"LabRecorder RCS가 열려 있지 않습니다: {host}:{port}")

    time.sleep(1.0)
    controller.start_recording(
        study_root=destination.parent,
        xdf_path=destination,
        update_wait_sec=2.2,
        settle_sec=0.5,
    )

    total_samples = int(duration_sec * srate)
    run_start_index = int(1.0 * srate)
    flash_on_index = int(1.5 * srate)
    flash_off_index = int(2.0 * srate)
    run_end_index = total_samples - int(1.0 * srate) - 1
    deadline = local_clock()

    try:
        for sample_index in range(total_samples):
            deadline += 1.0 / srate
            remaining = deadline - local_clock()
            if remaining > 0:
                time.sleep(remaining)
            stamp = local_clock()
            eeg_outlet.push_sample(
                synthetic_sample(stamp, sample_index, srate),
                timestamp=stamp,
            )

            if sample_index == run_start_index:
                marker.emit(EventCode.RUN_START, synthetic=True)
            elif sample_index == flash_on_index:
                marker.emit(EventCode.TIMING_FLASH_ON, synthetic=True)
            elif sample_index == flash_off_index:
                marker.emit(EventCode.TIMING_FLASH_OFF, synthetic=True)
            elif sample_index == run_end_index:
                marker.emit(EventCode.RUN_END, synthetic=True)
    finally:
        controller.stop_recording(xdf_path=destination)

    if not destination.exists():
        raise RuntimeError(f"LabRecorder가 XDF를 만들지 않았습니다: {destination}")

    return inspect_xdf(
        destination,
        marker_name="BrainVizSmokeMarkers",
        require_srate=srate,
        protocol="timing",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="합성 EEG/marker LabRecorder smoke test")
    parser.add_argument("output", type=Path, help="새로 만들 XDF 경로")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22345)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--json-out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.duration < 4.0:
        raise ValueError("--duration은 pre/post-roll을 위해 4초 이상이어야 합니다.")
    report = run_smoke_test(
        args.output,
        host=args.host,
        port=args.port,
        duration_sec=args.duration,
    )
    print_report(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 2 if report["decision"]["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
