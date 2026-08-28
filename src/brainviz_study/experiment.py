from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, load_config, validate_bids_label
from .events import EventCode, EventLog, MarkerOutlet, flip_with_marker
from .labrecorder import LabRecorderController, RunPaths, build_run_paths
from .psychopy_runtime import (
    UserAbort,
    create_window,
    draw_all,
    make_photodiode_patch,
    make_text,
    measure_refresh_rate,
    require_direct_keyboard_input_source,
    require_stream,
    validate_refresh_rate,
    wait_for_key,
    wait_with_abort,
)
from .stimuli import Trial, load_trials, select_and_order_trials


def _ensure_new_run(paths: RunPaths) -> None:
    existing = [path for path in (paths.xdf_path, paths.events_path) if path.exists()]
    if existing:
        joined = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"기존 run을 덮어쓰지 않습니다. run 번호를 바꾸세요:\n{joined}")


def _draw_state(
    text_stim: Any,
    patch: Any,
    text: str,
    patch_on: bool,
    config: ExperimentConfig,
) -> None:
    text_stim.text = text
    patch.fillColor = (1.0, 1.0, 1.0) if patch_on else config.display.background_color
    patch.lineColor = patch.fillColor
    drawables = [text_stim]
    if config.display.show_photodiode_patch:
        drawables.append(patch)
    draw_all(drawables)


def _trial_fields(trial: Trial, trial_number: int, block: int) -> dict[str, Any]:
    return {
        "block": block,
        "trial": trial_number,
        "trial_id": trial.trial_id,
        "item_id": trial.item_id,
        "condition": trial.condition,
        "is_practice": trial.is_practice,
        "target_position": trial.target_position,
    }


def _run_trial(
    *,
    window: Any,
    text_stim: Any,
    patch: Any,
    marker: MarkerOutlet,
    event_log: EventLog,
    trial: Trial,
    trial_number: int,
    block: int,
    config: ExperimentConfig,
) -> None:
    from psychopy.hardware import keyboard

    fields = _trial_fields(trial, trial_number, block)
    _draw_state(text_stim, patch, "", False, config)
    flip_with_marker(window, marker, event_log, EventCode.TRIAL_START, **fields)

    _draw_state(text_stim, patch, "+", False, config)
    flip_with_marker(window, marker, event_log, EventCode.FIXATION_ONSET, **fields)
    wait_with_abort(config.timing.fixation_sec, config.response.abort_key)

    for position, segment in enumerate(trial.segments, start=1):
        is_target = position == trial.target_position
        code = EventCode.TARGET_ONSET if is_target else EventCode.WORD_ONSET
        _draw_state(text_stim, patch, segment, is_target, config)
        flip_with_marker(
            window,
            marker,
            event_log,
            code,
            **fields,
            segment_position=position,
            segment=segment,
            is_target=is_target,
        )
        wait_with_abort(config.timing.segment_sec, config.response.abort_key)

        _draw_state(text_stim, patch, "", False, config)
        window.flip()
        wait_with_abort(config.timing.inter_segment_blank_sec, config.response.abort_key)

    wait_with_abort(config.timing.post_sentence_blank_sec, config.response.abort_key)

    response_correct: bool | None = None
    if trial.prompt:
        response_keyboard = keyboard.Keyboard()
        response_keyboard.clearEvents()
        text_stim.height = config.display.text_height * 0.75
        _draw_state(
            text_stim,
            patch,
            f"{trial.prompt}\n\n아니오: {config.response.no_key.upper()}    "
            f"예: {config.response.yes_key.upper()}",
            False,
            config,
        )
        window.callOnFlip(response_keyboard.clock.reset)
        flip_with_marker(window, marker, event_log, EventCode.QUESTION_ONSET, **fields)
        keys = response_keyboard.waitKeys(
            maxWait=config.timing.response_timeout_sec,
            keyList=[
                config.response.yes_key,
                config.response.no_key,
                config.response.abort_key,
            ],
            waitRelease=False,
        )
        text_stim.height = config.display.text_height
        if keys and keys[0].name == config.response.abort_key:
            raise UserAbort("사용자가 실험을 중단했습니다.")
        if keys:
            key = keys[0]
            response_correct = key.name == trial.correct_key
            response = marker.emit(
                EventCode.RESPONSE,
                **fields,
                response_key=key.name,
                response_time=float(key.rt),
                correct=response_correct,
            )
        else:
            response = marker.emit(EventCode.RESPONSE_TIMEOUT, **fields)
        event_log.add(response)

    _draw_state(text_stim, patch, "", False, config)
    flip_with_marker(window, marker, event_log, EventCode.TRIAL_END, **fields)
    event_log.flush()

    if trial.is_practice and trial.prompt:
        if response_correct is True:
            feedback = "정답입니다."
        elif response_correct is False:
            feedback = f"정답은 {trial.correct_key.upper()} 키입니다."
        else:
            feedback = f"응답이 없습니다. 정답은 {trial.correct_key.upper()} 키입니다."
        _draw_state(text_stim, patch, feedback, False, config)
        flip_with_marker(
            window,
            marker,
            event_log,
            EventCode.FEEDBACK_ONSET,
            **fields,
            response_correct=response_correct,
        )
        wait_with_abort(config.timing.practice_feedback_sec, config.response.abort_key)


def _run_timed_rest(
    *,
    window: Any,
    text_stim: Any,
    patch: Any,
    marker: MarkerOutlet,
    event_log: EventLog,
    block: int,
    next_trial: int,
    config: ExperimentConfig,
) -> None:
    from psychopy import core

    duration = config.timing.rest_duration_sec
    rest_clock = core.Clock()
    remaining = math.ceil(duration)
    _draw_state(
        text_stim,
        patch,
        f"잠시 쉬겠습니다.\n\n{remaining}",
        False,
        config,
    )
    window.callOnFlip(rest_clock.reset)
    flip_with_marker(
        window,
        marker,
        event_log,
        EventCode.REST_START,
        block=block,
        next_trial=next_trial,
        planned_duration_sec=duration,
    )
    event_log.flush()

    last_remaining = remaining
    while True:
        elapsed = rest_clock.getTime()
        remaining = max(0, math.ceil(duration - elapsed))
        if remaining == 0:
            break
        if remaining != last_remaining:
            _draw_state(
                text_stim,
                patch,
                f"잠시 쉬겠습니다.\n\n{remaining}",
                False,
                config,
            )
            window.flip()
            last_remaining = remaining
        wait_with_abort(
            min(0.02, max(0.0, duration - elapsed)),
            config.response.abort_key,
        )

    elapsed = rest_clock.getTime()
    _draw_state(text_stim, patch, "", False, config)
    flip_with_marker(
        window,
        marker,
        event_log,
        EventCode.REST_END,
        block=block,
        next_trial=next_trial,
        elapsed_sec=elapsed,
    )
    event_log.flush()


def run_experiment(
    *,
    config: ExperimentConfig,
    participant: str,
    session: str,
    run: int,
    list_id: str,
    windowed: bool,
    auto_record: bool,
    allow_missing_eeg: bool,
    ignore_refresh: bool,
) -> RunPaths:
    participant = validate_bids_label(participant, "participant")
    session = validate_bids_label(session, "session")
    trials = select_and_order_trials(load_trials(config.study.stimuli_path), list_id)
    if any(trial.prompt for trial in trials):
        require_direct_keyboard_input_source(
            (config.response.yes_key, config.response.no_key)
        )
    paths = build_run_paths(
        config.labrecorder.study_root,
        participant=participant,
        session=session,
        task=config.study.task,
        run=run,
    )
    _ensure_new_run(paths)
    practice_trials = [trial for trial in trials if trial.is_practice]
    main_trials = [trial for trial in trials if not trial.is_practice]
    has_questions = any(trial.prompt for trial in trials)
    practice_has_questions = any(trial.prompt for trial in practice_trials)

    window = None
    marker = None
    event_log = EventLog(paths.events_path)
    controller = LabRecorderController(config.labrecorder.host, config.labrecorder.port)
    recording_started = False

    try:
        window = create_window(config.display, windowed=windowed)
        measured_refresh = measure_refresh_rate(window)
        validate_refresh_rate(
            measured_refresh,
            config.display,
            strict=not (windowed or ignore_refresh),
        )

        if config.lsl.require_eeg_stream and not allow_missing_eeg:
            require_stream(config.lsl.expected_eeg_stream_name, config.lsl.resolve_timeout_sec)

        marker = MarkerOutlet(
            run_id=paths.run_id,
            stream_name=config.lsl.marker_stream_name,
            stream_type=config.lsl.marker_stream_type,
            source_id=config.lsl.marker_source_id,
        )

        if auto_record:
            if not controller.is_available():
                raise RuntimeError(
                    "LabRecorder RCS가 열려 있지 않습니다. "
                    "open_labrecorder.command를 먼저 실행하세요."
                )
            controller.start_recording(
                study_root=config.labrecorder.study_root,
                xdf_path=paths.xdf_path,
                settle_sec=config.labrecorder.start_settle_sec,
            )
            recording_started = True

        text_stim = make_text(window, config.display)
        patch = make_photodiode_patch(window, config.display)
        ready_lines = ["화면 중앙에 제시되는 문장을 자연스럽게 읽어주세요."]
        if has_questions:
            ready_lines.append("질문이 나오면 안내된 키로 답하세요.")
        ready_lines.append("\n준비되면 SPACE를 누르세요.")
        ready_text = "\n".join(ready_lines)
        _draw_state(text_stim, patch, ready_text, False, config)
        flip_with_marker(
            window,
            marker,
            event_log,
            EventCode.DISPLAY_READY,
            participant=participant,
            session=session,
            measured_refresh_hz=measured_refresh,
        )
        wait_for_key(config.response.continue_key, config.response.abort_key)

        _draw_state(text_stim, patch, "", False, config)
        flip_with_marker(
            window,
            marker,
            event_log,
            EventCode.RUN_START,
            participant=participant,
            session=session,
            list_id=list_id,
            trial_count=len(trials),
        )
        if practice_trials:
            practice_lines = ["먼저 연습을 진행합니다.", "문장을 자연스럽게 읽어보세요."]
            if practice_has_questions:
                practice_lines.extend(
                    [
                        "질문에 답하면 정답을 알려드립니다.",
                    ]
                )
            practice_lines.append("\n시작하려면 SPACE를 누르세요.")
            _draw_state(
                text_stim,
                patch,
                "\n".join(practice_lines),
                False,
                config,
            )
            flip_with_marker(
                window,
                marker,
                event_log,
                EventCode.PRACTICE_START,
                trial_count=len(practice_trials),
            )
            wait_for_key(config.response.continue_key, config.response.abort_key)
            for trial_number, trial in enumerate(practice_trials, start=1):
                _run_trial(
                    window=window,
                    text_stim=text_stim,
                    patch=patch,
                    marker=marker,
                    event_log=event_log,
                    trial=trial,
                    trial_number=trial_number,
                    block=0,
                    config=config,
                )

            main_lines = ["연습이 끝났습니다.", "이제 본 실험을 시작합니다."]
            if practice_has_questions:
                main_lines.append("본 실험에서는 응답 후 정답을 표시하지 않습니다.")
            main_lines.append("\n계속하려면 SPACE를 누르세요.")
            _draw_state(
                text_stim,
                patch,
                "\n".join(main_lines),
                False,
                config,
            )
            flip_with_marker(
                window,
                marker,
                event_log,
                EventCode.PRACTICE_END,
                completed=True,
            )
            event_log.flush()
            wait_for_key(config.response.continue_key, config.response.abort_key)

        _draw_state(text_stim, patch, "", False, config)
        flip_with_marker(
            window,
            marker,
            event_log,
            EventCode.BLOCK_START,
            block=1,
            phase="main",
            trial_count=len(main_trials),
        )

        for trial_number, trial in enumerate(main_trials, start=1):
            break_every = config.timing.break_every_trials
            if break_every and trial_number > 1 and (trial_number - 1) % break_every == 0:
                _run_timed_rest(
                    window=window,
                    text_stim=text_stim,
                    patch=patch,
                    marker=marker,
                    event_log=event_log,
                    block=1,
                    next_trial=trial_number,
                    config=config,
                )

            _run_trial(
                window=window,
                text_stim=text_stim,
                patch=patch,
                marker=marker,
                event_log=event_log,
                trial=trial,
                trial_number=trial_number,
                block=1,
                config=config,
            )

        _draw_state(text_stim, patch, "", False, config)
        flip_with_marker(window, marker, event_log, EventCode.BLOCK_END, block=1)
        flip_with_marker(window, marker, event_log, EventCode.RUN_END, completed=True)
        event_log.flush()
        wait_with_abort(0.25, config.response.abort_key)

        if recording_started:
            controller.stop_recording(xdf_path=paths.xdf_path)
            recording_started = False

        _draw_state(text_stim, patch, "실험이 종료되었습니다.", False, config)
        window.flip()
        wait_with_abort(1.0, config.response.abort_key)
        return paths
    except (UserAbort, KeyboardInterrupt):
        if marker is not None:
            aborted = marker.emit(EventCode.ABORT, reason="operator_abort")
            event_log.add(aborted)
        event_log.flush()
        raise
    except Exception as error:
        if marker is not None:
            aborted = marker.emit(EventCode.ABORT, reason=type(error).__name__)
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
    parser = argparse.ArgumentParser(description="BrainViz 한국어 RSVP EEG 실험")
    parser.add_argument("--config", type=Path, default=Path("config/experiment.example.toml"))
    parser.add_argument("--participant", required=True, help="비식별 label, 예: P001")
    parser.add_argument("--session", required=True, help="예: S001")
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--list-id", required=True)
    parser.add_argument("--windowed", action="store_true", help="개발용 창 모드")
    parser.add_argument("--no-auto-record", action="store_true")
    parser.add_argument("--allow-missing-eeg", action="store_true", help="marker-only 개발 시험")
    parser.add_argument("--ignore-refresh", action="store_true", help="개발용 refresh 검사 완화")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    try:
        paths = run_experiment(
            config=config,
            participant=args.participant,
            session=args.session,
            run=args.run,
            list_id=args.list_id,
            windowed=args.windowed,
            auto_record=config.labrecorder.auto_control and not args.no_auto_record,
            allow_missing_eeg=args.allow_missing_eeg,
            ignore_refresh=args.ignore_refresh,
        )
    except (UserAbort, KeyboardInterrupt) as error:
        print(str(error) or "운영자가 실험을 중단했습니다.", file=sys.stderr)
        return 130
    print(f"XDF 예정 경로: {paths.xdf_path}")
    print(f"행동 event 경로: {paths.events_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
