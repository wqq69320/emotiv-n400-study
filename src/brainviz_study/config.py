from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_BIDS_LABEL = re.compile(r"^[A-Za-z0-9]+$")


@dataclass(frozen=True)
class StudyConfig:
    task: str
    stimuli_path: Path


@dataclass(frozen=True)
class DisplayConfig:
    full_screen: bool
    screen: int
    monitor_name: str
    background_color: tuple[float, float, float]
    text_color: tuple[float, float, float]
    font: str
    text_height: float
    expected_refresh_hz: float
    refresh_tolerance_hz: float
    show_photodiode_patch: bool


@dataclass(frozen=True)
class TimingConfig:
    fixation_sec: float
    segment_sec: float
    inter_segment_blank_sec: float
    post_sentence_blank_sec: float
    practice_feedback_sec: float
    response_timeout_sec: float
    break_every_trials: int
    rest_duration_sec: float


@dataclass(frozen=True)
class ResponseConfig:
    yes_key: str
    no_key: str
    continue_key: str
    abort_key: str


@dataclass(frozen=True)
class LslConfig:
    marker_stream_name: str
    marker_stream_type: str
    marker_source_id: str
    expected_eeg_stream_name: str
    resolve_timeout_sec: float
    require_eeg_stream: bool


@dataclass(frozen=True)
class LabRecorderConfig:
    auto_control: bool
    host: str
    port: int
    study_root: Path
    start_settle_sec: float


@dataclass(frozen=True)
class ExperimentConfig:
    source_path: Path
    study: StudyConfig
    display: DisplayConfig
    timing: TimingConfig
    response: ResponseConfig
    lsl: LslConfig
    labrecorder: LabRecorderConfig


def validate_bids_label(value: str, field: str) -> str:
    if not _BIDS_LABEL.fullmatch(value):
        raise ValueError(f"{field}는 영문자와 숫자만 사용할 수 있습니다: {value!r}")
    return value


def build_run_id(participant: str, session: str, task: str, run: int) -> str:
    participant = validate_bids_label(participant, "participant")
    session = validate_bids_label(session, "session")
    task = validate_bids_label(task, "task")
    if run < 1:
        raise ValueError("run은 1 이상이어야 합니다.")
    return f"sub-{participant}_ses-{session}_task-{task}_run-{run:03d}"


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"설정 파일에 [{name}] section이 필요합니다.")
    return value


def _color(value: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field}는 -1~1 범위 숫자 3개여야 합니다.")
    result = tuple(float(item) for item in value)
    if any(item < -1.0 or item > 1.0 for item in result):
        raise ValueError(f"{field} 값은 -1~1 범위여야 합니다.")
    return result  # type: ignore[return-value]


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path

    candidates = (
        Path.cwd() / path,
        config_path.parent / path,
        config_path.parent.parent / path,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[-1].resolve()


def _positive(value: Any, field: str, allow_zero: bool = False) -> float:
    result = float(value)
    if result < 0 if allow_zero else result <= 0:
        comparator = "0 이상" if allow_zero else "0보다 큰"
        raise ValueError(f"{field}는 {comparator} 값이어야 합니다.")
    return result


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    study = _section(raw, "study")
    display = _section(raw, "display")
    timing = _section(raw, "timing")
    response = _section(raw, "response")
    lsl = _section(raw, "lsl")
    labrecorder = _section(raw, "labrecorder")

    task = validate_bids_label(str(study["task"]), "task")
    break_every = int(timing["break_every_trials"])
    if break_every < 0:
        raise ValueError("break_every_trials는 0 이상이어야 합니다.")

    result = ExperimentConfig(
        source_path=config_path,
        study=StudyConfig(
            task=task,
            stimuli_path=_resolve_path(str(study["stimuli_path"]), config_path),
        ),
        display=DisplayConfig(
            full_screen=bool(display["full_screen"]),
            screen=int(display["screen"]),
            monitor_name=str(display["monitor_name"]),
            background_color=_color(display["background_color"], "background_color"),
            text_color=_color(display["text_color"], "text_color"),
            font=str(display["font"]),
            text_height=_positive(display["text_height"], "text_height"),
            expected_refresh_hz=_positive(
                display["expected_refresh_hz"], "expected_refresh_hz"
            ),
            refresh_tolerance_hz=_positive(
                display["refresh_tolerance_hz"], "refresh_tolerance_hz", allow_zero=True
            ),
            show_photodiode_patch=bool(display["show_photodiode_patch"]),
        ),
        timing=TimingConfig(
            fixation_sec=_positive(timing["fixation_sec"], "fixation_sec"),
            segment_sec=_positive(timing["segment_sec"], "segment_sec"),
            inter_segment_blank_sec=_positive(
                timing["inter_segment_blank_sec"],
                "inter_segment_blank_sec",
                allow_zero=True,
            ),
            post_sentence_blank_sec=_positive(
                timing["post_sentence_blank_sec"],
                "post_sentence_blank_sec",
                allow_zero=True,
            ),
            practice_feedback_sec=_positive(
                timing["practice_feedback_sec"],
                "practice_feedback_sec",
                allow_zero=True,
            ),
            response_timeout_sec=_positive(
                timing["response_timeout_sec"], "response_timeout_sec"
            ),
            break_every_trials=break_every,
            rest_duration_sec=_positive(
                timing["rest_duration_sec"], "rest_duration_sec"
            ),
        ),
        response=ResponseConfig(
            yes_key=str(response["yes_key"]),
            no_key=str(response["no_key"]),
            continue_key=str(response["continue_key"]),
            abort_key=str(response["abort_key"]),
        ),
        lsl=LslConfig(
            marker_stream_name=str(lsl["marker_stream_name"]),
            marker_stream_type=str(lsl["marker_stream_type"]),
            marker_source_id=str(lsl["marker_source_id"]),
            expected_eeg_stream_name=str(lsl["expected_eeg_stream_name"]),
            resolve_timeout_sec=_positive(lsl["resolve_timeout_sec"], "resolve_timeout_sec"),
            require_eeg_stream=bool(lsl["require_eeg_stream"]),
        ),
        labrecorder=LabRecorderConfig(
            auto_control=bool(labrecorder["auto_control"]),
            host=str(labrecorder["host"]),
            port=int(labrecorder["port"]),
            study_root=_resolve_path(str(labrecorder["study_root"]), config_path),
            start_settle_sec=_positive(
                labrecorder["start_settle_sec"], "start_settle_sec", allow_zero=True
            ),
        ),
    )

    if not result.study.stimuli_path.is_file():
        raise FileNotFoundError(f"stimulus CSV를 찾을 수 없습니다: {result.study.stimuli_path}")
    if not 1 <= result.labrecorder.port <= 65535:
        raise ValueError("LabRecorder port는 1~65535 범위여야 합니다.")
    return result
