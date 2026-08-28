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
from brainviz_study.model_dataset import (
    CodedInterval,
    RunEvents,
    build_model_dataset,
    build_time_mapper,
    load_interval_csv,
    parse_video_timestamp,
)


def _config(tmp_path: Path) -> AnalysisConfig:
    return AnalysisConfig(
        path=tmp_path / "analysis.toml",
        study=AnalysisStudyConfig(
            stimuli_path=tmp_path / "stimuli.csv",
            sourcedata_root=tmp_path / "sourcedata",
            derivatives_root=tmp_path / "preprocessing",
            expected_main_trials=2,
            expected_sampling_rate_hz=128.0,
        ),
        preprocessing=PreprocessingConfig(0.1, 30.0, "average", 250.0, 0.5),
        epochs=EpochConfig(-0.2, 1.0, -0.2, 0.0),
        observer_annotations=ObserverAnnotationConfig("block_start", 0.5, 1.0, 0.05),
        windows=(MeasurementWindow("n400", "target", 0.3, 0.5, ("P7",)),),
        conditions=(ConditionDefinition("SET_A", "low", "normal"),),
    )


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_parse_video_timestamp_mm_ss_ms() -> None:
    assert parse_video_timestamp("00:17:000") == pytest.approx(17.0)
    assert parse_video_timestamp("01:08:250") == pytest.approx(68.25)
    assert parse_video_timestamp("10:59:5") == pytest.approx(659.005)

    with pytest.raises(ValueError, match="MM:SS:MS"):
        parse_video_timestamp("01:60:000")


def test_interval_csv_requires_exact_header_and_valid_intervals(tmp_path: Path) -> None:
    path = tmp_path / "movement.csv"
    path.write_text(
        "start,end\n00:17:000,00:18:250\n00:28:000,00:40:000\n",
        encoding="utf-8",
    )
    intervals = load_interval_csv(path)
    assert [(row.start_sec, row.end_sec) for row in intervals] == [
        (17.0, 18.25),
        (28.0, 40.0),
    ]

    path.write_text("onset,end\n00:01:000,00:02:000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="start,end"):
        load_interval_csv(path)


def test_rest_anchors_create_piecewise_video_to_xdf_mapping() -> None:
    coded_rests = [
        CodedInterval(2, "01:39:000", "01:59:000", 99.0, 119.0),
    ]
    events = RunEvents(
        block_start_xdf=1000.0,
        block_end_xdf=1600.0,
        rest_intervals_xdf=((1100.0, 1120.0),),
    )
    mapper = build_time_mapper(coded_rests, events)

    assert mapper.method == "piecewise_rest_anchors"
    assert mapper.map(99.0) == pytest.approx(100.0)
    assert mapper.map(119.0) == pytest.approx(120.0)
    assert all(rate > 0 for rate in mapper.segment_rates)


def test_build_model_dataset_is_versioned_and_excludes_movement(tmp_path: Path) -> None:
    config = _config(tmp_path)
    run_id = "sub-P001_ses-S001_task-sentence_run-001"
    feature_path = (
        config.study.derivatives_root / "sub-P001/ses-S001/eeg" / f"{run_id}_trial_features.tsv"
    )
    common = {
        "participant": "P001",
        "run_id": run_id,
        "condition": "SET_A",
        "anchor": "target",
        "window": "n400",
        "retained": "True",
        "rejection_reason": "",
        "amplitude_uv": "-2.0",
        "observer_overlap_run_start": "True",
    }
    _write_tsv(
        feature_path,
        [
            {
                **common,
                "trial": "1",
                "trial_id": "trial-1",
                "lsl_time": "110.5",
            },
            {
                **common,
                "trial": "2",
                "trial_id": "trial-2",
                "lsl_time": "120.0",
            },
        ],
    )
    events_path = config.study.sourcedata_root / "sub-P001/ses-S001/eeg" / f"{run_id}_events.tsv"
    _write_tsv(
        events_path,
        [
            {"trial_type": "BLOCK_START", "lsl_time": "100.0"},
            {"trial_type": "BLOCK_END", "lsl_time": "200.0"},
        ],
    )
    movement_path = (
        config.study.sourcedata_root
        / "sub-P001/ses-S001/beh/video_annotations/video-v001"
        / f"{run_id}_movement.csv"
    )
    movement_path.parent.mkdir(parents=True)
    movement_path.write_text(
        "start,end\n00:10:000,00:11:000\n",
        encoding="utf-8",
    )

    report = build_model_dataset(
        config=config,
        annotation_version="video-v001",
        analysis_id="analysis-v001",
        output_root=tmp_path / "model-ready",
        requested_participants=("P001", "P002"),
    )

    assert report["participants"] == ["P001"]
    assert report["missing_eeg_participants"] == ["P002"]
    assert report["input_rows"] == 2
    assert report["model_ready_rows"] == 1
    with (tmp_path / "model-ready/analysis-v001/all_epochs_with_qc.tsv").open(
        encoding="utf-8"
    ) as handle:
        assert "observer_overlap_run_start" not in next(csv.reader(handle, delimiter="\t"))
    manifest = json.loads(
        (tmp_path / "model-ready/analysis-v001/manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["time_reference"] == "BLOCK_START"

    with pytest.raises(FileExistsError, match="덮어쓰지"):
        build_model_dataset(
            config=config,
            annotation_version="video-v001",
            analysis_id="analysis-v001",
            output_root=tmp_path / "model-ready",
            requested_participants=("P001",),
        )


def test_automatic_qc_reason_keeps_multiple_channels_as_one_reason(tmp_path: Path) -> None:
    config = _config(tmp_path)
    from brainviz_study.model_dataset import annotate_feature_rows

    rows = annotate_feature_rows(
        [
            {
                "participant": "P001",
                "run_id": "sub-P001_ses-S001_task-sentence_run-001",
                "condition": "SET_A",
                "anchor": "target",
                "window": "n400",
                "trial_id": "trial-1",
                "lsl_time": "100.0",
                "retained": "False",
                "rejection_reason": "P7|P8",
                "amplitude_uv": "",
            }
        ],
        movements_xdf=[],
        rest_intervals_xdf=(),
        config=config,
    )
    assert rows[0]["model_exclusion_reason"] == "automatic_qc:P7+P8"
