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
from brainviz_study.video_annotation_import import (
    canonical_video_timestamp,
    import_combined_annotation_file,
    load_combined_annotation_csv,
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


def _write_events(path: Path) -> None:
    path.parent.mkdir(parents=True)
    rows = [
        {"trial_type": "BLOCK_START", "lsl_time": "100.0"},
        {"trial_type": "REST_START", "lsl_time": "160.0"},
        {"trial_type": "REST_END", "lsl_time": "180.0"},
        {"trial_type": "BLOCK_END", "lsl_time": "220.0"},
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_canonical_timestamp_accepts_missing_millisecond_field() -> None:
    assert canonical_video_timestamp("04:58") == (
        "04:58:000",
        298.0,
        "missing_milliseconds_assumed_zero",
    )
    assert canonical_video_timestamp("0:12:06") == (
        "00:12:006",
        12.006,
        "canonical_zero_padding",
    )


def test_combined_csv_quarantines_invalid_interval(tmp_path: Path) -> None:
    source = tmp_path / "P001.csv"
    source.write_text(
        "start,end,,\n00:02:18,00:04:17,,\n06:28:12,06:03:11,,\n,,01:00:00,01:20:00\n",
        encoding="utf-8",
    )
    parsed = load_combined_annotation_csv(source)
    assert len(parsed.movements) == 1
    assert len(parsed.rests) == 1
    assert parsed.quarantined[0]["code"] == "end_before_start"


def test_import_preserves_source_and_writes_normalized_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    run_id = "sub-P001_ses-S001_task-sentence_run-001"
    events = config.study.sourcedata_root / "sub-P001/ses-S001/eeg" / f"{run_id}_events.tsv"
    _write_events(events)
    source = tmp_path / "P001.csv"
    source.write_text(
        "start,end,,\n00:10:00,00:12:00,,\n00:15,00:16:00,,\n,,01:00:00,01:20:00\n",
        encoding="utf-8",
    )

    report = import_combined_annotation_file(source, config=config, version="video-v001")

    assert report["counts"]["movement_imported"] == 2
    assert report["counts"]["video_rest_anchors"] == 1
    destination = Path(report["outputs"]["movement"]).parent
    assert (destination / f"{run_id}_source_combined.csv").read_bytes() == source.read_bytes()
    assert Path(report["outputs"]["movement"]).read_text(encoding="utf-8").splitlines()[2] == (
        "00:15:000,00:16:000"
    )
    stored = json.loads(
        (destination / f"{run_id}_annotation_import.json").read_text(encoding="utf-8")
    )
    assert stored["alignment_method"] == "piecewise_rest_anchors"

    with pytest.raises(FileExistsError, match="덮어쓰지"):
        import_combined_annotation_file(source, config=config, version="video-v001")
