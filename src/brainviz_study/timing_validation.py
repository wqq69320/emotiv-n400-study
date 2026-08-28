from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from .config import load_config, validate_bids_label
from .events import EventCode, EventLog, MarkerOutlet, flip_with_marker
from .labrecorder import LabRecorderController, build_run_paths
from .psychopy_runtime import (
    UserAbort,
    create_window,
    draw_all,
    make_photodiode_patch,
    make_text,
    measure_refresh_rate,
    require_stream,
    validate_refresh_rate,
    wait_for_key,
)


def _write_timing_report(
    path: Path,
    *,
    run_id: str,
    measured_refresh_hz: float,
    frame_intervals: list[float],
    expected_markers: int,
) -> dict[str, Any]:
    median = statistics.median(frame_intervals) if frame_intervals else float("nan")
    threshold = median * 1.5
    dropped = sum(interval > threshold for interval in frame_intervals)
    report = {
        "schema": "brainviz.timing_qc.v1",
        "run_id": run_id,
        "measured_refresh_hz": measured_refresh_hz,
        "frame_count": len(frame_intervals),
        "frame_interval_median_sec": median,
        "frame_interval_max_sec": max(frame_intervals, default=float("nan")),
        "dropped_frame_threshold_sec": threshold,
        "dropped_frame_count": dropped,
        "dropped_frame_fraction": dropped / len(frame_intervals) if frame_intervals else 1.0,
        "expected_flash_marker_count": expected_markers,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_timing_validation(args: argparse.Namespace) -> int:
    from psychopy import event

    config = load_config(args.config)
    participant = validate_bids_label(args.participant, "participant")
    session = validate_bids_label(args.session, "session")
    paths = build_run_paths(
        config.labrecorder.study_root,
        participant=participant,
        session=session,
        task="timing",
        run=args.run,
    )
    if paths.xdf_path.exists() or paths.events_path.exists():
        raise FileExistsError("같은 timing run이 이미 있습니다. --run 값을 바꾸세요.")

    window = None
    marker = None
    event_log = EventLog(paths.events_path)
    controller = LabRecorderController(config.labrecorder.host, config.labrecorder.port)
    recording_started = False

    try:
        window = create_window(config.display, windowed=args.windowed)
        measured = measure_refresh_rate(window)
        refresh_hz = validate_refresh_rate(
            measured,
            config.display,
            strict=not (args.windowed or args.ignore_refresh),
        )
        if config.lsl.require_eeg_stream and not args.allow_missing_eeg:
            require_stream(config.lsl.expected_eeg_stream_name, config.lsl.resolve_timeout_sec)

        marker = MarkerOutlet(
            run_id=paths.run_id,
            stream_name=config.lsl.marker_stream_name,
            stream_type=config.lsl.marker_stream_type,
            source_id=config.lsl.marker_source_id,
        )
        if config.labrecorder.auto_control and not args.no_auto_record:
            if not controller.is_available():
                raise RuntimeError("LabRecorder RCS가 열려 있지 않습니다.")
            controller.start_recording(
                study_root=config.labrecorder.study_root,
                xdf_path=paths.xdf_path,
                settle_sec=config.labrecorder.start_settle_sec,
            )
            recording_started = True

        text_stim = make_text(window, config.display)
        patch = make_photodiode_patch(window, config.display)
        text_stim.text = "화면 타이밍 시험을 시작합니다.\n\n준비되면 SPACE를 누르세요."
        patch.fillColor = config.display.background_color
        patch.lineColor = patch.fillColor
        draw_all([text_stim, patch])
        flip_with_marker(window, marker, event_log, EventCode.DISPLAY_READY, mode="timing")
        wait_for_key(config.response.continue_key, config.response.abort_key)

        text_stim.text = ""
        draw_all([text_stim, patch])
        flip_with_marker(
            window,
            marker,
            event_log,
            EventCode.RUN_START,
            mode="timing",
            cycles=args.cycles,
            measured_refresh_hz=refresh_hz,
        )

        half_cycle_frames = max(1, round(args.half_cycle_sec * refresh_hz))
        window.frameIntervals = []
        window.recordFrameIntervals = True
        for cycle in range(1, args.cycles + 1):
            for is_on, code in (
                (True, EventCode.TIMING_FLASH_ON),
                (False, EventCode.TIMING_FLASH_OFF),
            ):
                patch.fillColor = (1.0, 1.0, 1.0) if is_on else config.display.background_color
                patch.lineColor = patch.fillColor
                for frame in range(half_cycle_frames):
                    patch.draw()
                    if frame == 0:
                        flip_with_marker(
                            window,
                            marker,
                            event_log,
                            code,
                            cycle=cycle,
                            state=int(is_on),
                        )
                    else:
                        window.flip()
                    if event.getKeys(keyList=[config.response.abort_key]):
                        raise UserAbort("사용자가 timing 시험을 중단했습니다.")

        window.recordFrameIntervals = False
        frame_intervals = [float(value) for value in window.frameIntervals]
        patch.fillColor = config.display.background_color
        patch.lineColor = patch.fillColor
        patch.draw()
        flip_with_marker(window, marker, event_log, EventCode.RUN_END, completed=True)
        event_log.flush()

        if recording_started:
            controller.stop_recording(xdf_path=paths.xdf_path)
            recording_started = False

        report_path = (
            config.labrecorder.study_root.parent
            / "derivatives"
            / "timing"
            / f"{paths.run_id}_display_timing.json"
        )
        report = _write_timing_report(
            report_path,
            run_id=paths.run_id,
            measured_refresh_hz=refresh_hz,
            frame_intervals=frame_intervals,
            expected_markers=args.cycles * 2,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"XDF 예정 경로: {paths.xdf_path}")
        print(f"display timing report: {report_path}")
        return 0
    except UserAbort:
        if marker is not None:
            aborted = marker.emit(EventCode.ABORT, reason="user_abort", mode="timing")
            event_log.add(aborted)
        event_log.flush()
        raise
    except Exception as error:
        if marker is not None:
            aborted = marker.emit(
                EventCode.ABORT, reason=type(error).__name__, mode="timing"
            )
            event_log.add(aborted)
        event_log.flush()
        raise
    finally:
        if recording_started:
            try:
                controller.stop_recording(xdf_path=paths.xdf_path)
            except (OSError, RuntimeError, TimeoutError):
                pass
        event_log.flush()
        if window is not None:
            window.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PsychoPy/LSL 화면 marker timing 시험")
    parser.add_argument("--config", type=Path, default=Path("config/experiment.example.toml"))
    parser.add_argument("--participant", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--cycles", type=int, default=120)
    parser.add_argument("--half-cycle-sec", type=float, default=0.25)
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--no-auto-record", action="store_true")
    parser.add_argument("--allow-missing-eeg", action="store_true")
    parser.add_argument("--ignore-refresh", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cycles < 1 or args.half_cycle_sec <= 0:
        raise ValueError("cycles는 1 이상, half-cycle-sec는 0보다 커야 합니다.")
    try:
        return run_timing_validation(args)
    except UserAbort as error:
        print(str(error), file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
