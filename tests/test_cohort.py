import csv
import json
from pathlib import Path

import pytest

from brainviz_study.analysis_config import (
    AnalysisConfig,
    AnalysisStudyConfig,
    ConditionDefinition,
    EpochConfig,
    MeasurementWindow,
    ObserverAnnotationConfig,
    PreprocessingConfig,
)
from brainviz_study.cohort import build_cohort_report, condition_contrasts

DEFINITIONS = (
    ConditionDefinition("SET_A", "low", "normal"),
    ConditionDefinition("SET_B", "low", "violation"),
    ConditionDefinition("SET_C", "high", "violation"),
    ConditionDefinition("SET_D", "high", "normal"),
)


def test_factorial_condition_contrasts() -> None:
    contrasts = condition_contrasts(
        {
            "SET_A": -2.0,
            "SET_B": -4.0,
            "SET_C": 1.0,
            "SET_D": 3.0,
        },
        DEFINITIONS,
    )

    assert contrasts["semantic_low_minus_high_uv"] == -5.0
    assert contrasts["grammar_violation_minus_normal_uv"] == -2.0
    assert contrasts["semantic_x_grammar_uv"] == pytest.approx(0.0)


def test_condition_contrast_requires_every_cell() -> None:
    with pytest.raises(ValueError, match="condition mean"):
        condition_contrasts({"SET_A": 0.0}, DEFINITIONS)


def test_cohort_can_use_model_ready_epochs(tmp_path: Path) -> None:
    config = AnalysisConfig(
        path=tmp_path / "analysis.toml",
        study=AnalysisStudyConfig(
            stimuli_path=tmp_path / "stimuli.csv",
            sourcedata_root=tmp_path / "sourcedata",
            derivatives_root=tmp_path / "preprocessing",
            expected_main_trials=4,
            expected_sampling_rate_hz=128.0,
        ),
        preprocessing=PreprocessingConfig(0.1, 30.0, "average", 250.0, 0.5),
        epochs=EpochConfig(-0.2, 1.0, -0.2, 0.0),
        observer_annotations=ObserverAnnotationConfig("block_start", 0.5, 1.0, 0.05),
        windows=(MeasurementWindow("n400", "target", 0.3, 0.5, ("P7",)),),
        conditions=DEFINITIONS,
    )
    rows = [
        {
            "participant": participant,
            "anchor": "target",
            "window": "n400",
            "condition": condition,
            "retained": "True",
            "amplitude_uv": str(amplitude),
            "model_eligible": "True",
        }
        for participant in ("P001", "P002")
        for condition, amplitude in zip(
            ("SET_A", "SET_B", "SET_C", "SET_D"),
            (-2.0, -4.0, 1.0, 3.0),
            strict=True,
        )
    ]
    model_ready = tmp_path / "model_ready_epochs.tsv"
    with model_ready.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    report = build_cohort_report(
        config=config,
        output_root=tmp_path / "group",
        model_ready_path=model_ready,
    )

    assert report["input_mode"] == "movement_qc_epochs"
    assert report["participants"] == ["P001", "P002"]
    stored = json.loads((tmp_path / "group/cohort_summary.json").read_text(encoding="utf-8"))
    assert stored["summary"]["n400"]["contrasts"]["semantic_low_minus_high_uv"]["mean_uv"] == -5.0
