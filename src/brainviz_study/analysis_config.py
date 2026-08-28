from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AnalysisStudyConfig:
    stimuli_path: Path
    sourcedata_root: Path
    derivatives_root: Path
    expected_main_trials: int
    expected_sampling_rate_hz: float


@dataclass(frozen=True)
class PreprocessingConfig:
    highpass_hz: float
    lowpass_hz: float
    reference: str
    reject_peak_to_peak_uv: float
    flat_peak_to_peak_uv: float


@dataclass(frozen=True)
class EpochConfig:
    tmin_sec: float
    tmax_sec: float
    baseline_tmin_sec: float
    baseline_tmax_sec: float


@dataclass(frozen=True)
class ObserverAnnotationConfig:
    reference: str
    pre_padding_sec: float
    post_padding_sec: float
    alignment_uncertainty_sec: float = 0.05


@dataclass(frozen=True)
class MeasurementWindow:
    name: str
    anchor: str
    tmin_sec: float
    tmax_sec: float
    channels: tuple[str, ...]


@dataclass(frozen=True)
class ConditionDefinition:
    name: str
    semantic_fit: str
    grammar: str


@dataclass(frozen=True)
class AnalysisConfig:
    path: Path
    study: AnalysisStudyConfig
    preprocessing: PreprocessingConfig
    epochs: EpochConfig
    observer_annotations: ObserverAnnotationConfig
    windows: tuple[MeasurementWindow, ...]
    conditions: tuple[ConditionDefinition, ...]

    @property
    def condition_names(self) -> tuple[str, ...]:
        return tuple(condition.name for condition in self.conditions)

    def windows_for_anchor(self, anchor: str) -> tuple[MeasurementWindow, ...]:
        return tuple(window for window in self.windows if window.anchor == anchor)


def _required(table: dict[str, Any], key: str, section: str) -> Any:
    if key not in table:
        raise ValueError(f"analysis config [{section}]에 {key!r}가 없습니다.")
    return table[key]


def _resolve_from_config(config_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    repository_root = config_path.parent.parent
    return (repository_root / candidate).resolve()


def load_analysis_config(path: str | Path) -> AnalysisConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    study_raw = raw.get("study", {})
    preprocessing_raw = raw.get("preprocessing", {})
    epochs_raw = raw.get("epochs", {})
    observer_raw = raw.get("observer_annotations", {})
    windows_raw = raw.get("windows", {})
    conditions_raw = raw.get("conditions", {})

    study = AnalysisStudyConfig(
        stimuli_path=_resolve_from_config(
            config_path, str(_required(study_raw, "stimuli_path", "study"))
        ),
        sourcedata_root=_resolve_from_config(
            config_path, str(study_raw.get("sourcedata_root", "data/sourcedata"))
        ),
        derivatives_root=_resolve_from_config(
            config_path, str(_required(study_raw, "derivatives_root", "study"))
        ),
        expected_main_trials=int(
            _required(study_raw, "expected_main_trials", "study")
        ),
        expected_sampling_rate_hz=float(
            _required(study_raw, "expected_sampling_rate_hz", "study")
        ),
    )
    preprocessing = PreprocessingConfig(
        highpass_hz=float(_required(preprocessing_raw, "highpass_hz", "preprocessing")),
        lowpass_hz=float(_required(preprocessing_raw, "lowpass_hz", "preprocessing")),
        reference=str(_required(preprocessing_raw, "reference", "preprocessing")),
        reject_peak_to_peak_uv=float(
            _required(preprocessing_raw, "reject_peak_to_peak_uv", "preprocessing")
        ),
        flat_peak_to_peak_uv=float(
            _required(preprocessing_raw, "flat_peak_to_peak_uv", "preprocessing")
        ),
    )
    epochs = EpochConfig(
        tmin_sec=float(_required(epochs_raw, "tmin_sec", "epochs")),
        tmax_sec=float(_required(epochs_raw, "tmax_sec", "epochs")),
        baseline_tmin_sec=float(
            _required(epochs_raw, "baseline_tmin_sec", "epochs")
        ),
        baseline_tmax_sec=float(
            _required(epochs_raw, "baseline_tmax_sec", "epochs")
        ),
    )
    observer_annotations = ObserverAnnotationConfig(
        reference=str(observer_raw.get("reference", "unknown")),
        pre_padding_sec=float(observer_raw.get("pre_padding_sec", 0.5)),
        post_padding_sec=float(observer_raw.get("post_padding_sec", 1.0)),
        alignment_uncertainty_sec=float(
            observer_raw.get("alignment_uncertainty_sec", 0.05)
        ),
    )

    windows = tuple(
        MeasurementWindow(
            name=name,
            anchor=str(_required(values, "anchor", f"windows.{name}")),
            tmin_sec=float(_required(values, "tmin_sec", f"windows.{name}")),
            tmax_sec=float(_required(values, "tmax_sec", f"windows.{name}")),
            channels=tuple(str(channel) for channel in values.get("channels", [])),
        )
        for name, values in windows_raw.items()
    )
    conditions = tuple(
        ConditionDefinition(
            name=name,
            semantic_fit=str(
                _required(values, "semantic_fit", f"conditions.{name}")
            ),
            grammar=str(_required(values, "grammar", f"conditions.{name}")),
        )
        for name, values in conditions_raw.items()
    )

    if study.expected_main_trials <= 0:
        raise ValueError("expected_main_trials는 1 이상이어야 합니다.")
    if not 0 <= preprocessing.highpass_hz < preprocessing.lowpass_hz:
        raise ValueError("filter 범위가 올바르지 않습니다.")
    if not epochs.tmin_sec <= epochs.baseline_tmin_sec <= epochs.baseline_tmax_sec <= 0:
        raise ValueError("baseline은 epoch 시작 이후부터 0초까지여야 합니다.")
    if epochs.tmax_sec <= 0:
        raise ValueError("epoch 종료 시점은 0초보다 커야 합니다.")
    if observer_annotations.reference not in {
        "unknown",
        "run_start",
        "display_ready",
        "block_start",
    }:
        raise ValueError(
            "observer annotation reference는 unknown, run_start, display_ready, "
            "block_start 중 하나여야 합니다."
        )
    if (
        observer_annotations.pre_padding_sec < 0
        or observer_annotations.post_padding_sec < 0
        or observer_annotations.alignment_uncertainty_sec < 0
    ):
        raise ValueError("observer annotation padding/uncertainty는 0 이상이어야 합니다.")
    if not windows:
        raise ValueError("measurement window가 하나 이상 필요합니다.")
    if any(window.anchor not in {"target", "predicate"} for window in windows):
        raise ValueError("window anchor는 target 또는 predicate여야 합니다.")
    if any(
        not epochs.tmin_sec <= window.tmin_sec < window.tmax_sec <= epochs.tmax_sec
        for window in windows
    ):
        raise ValueError("measurement window는 epoch 범위 안에 있어야 합니다.")
    if not conditions:
        raise ValueError("condition 정의가 하나 이상 필요합니다.")

    return AnalysisConfig(
        path=config_path,
        study=study,
        preprocessing=preprocessing,
        epochs=epochs,
        observer_annotations=observer_annotations,
        windows=windows,
        conditions=conditions,
    )
