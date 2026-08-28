from pathlib import Path

import pytest

from brainviz_study.config import build_run_id, load_config, validate_bids_label

ROOT = Path(__file__).resolve().parents[1]


def test_load_example_config() -> None:
    config = load_config(ROOT / "config" / "experiment.example.toml")

    assert config.study.task == "sentence"
    assert config.display.monitor_name == "BrainVizMacBook"
    assert config.timing.practice_feedback_sec == 0.8
    assert config.timing.rest_duration_sec == 20.0
    assert config.study.stimuli_path.name == "example_timing_only.csv"
    assert config.lsl.expected_eeg_stream_name == "EmotivDataStream-EEG"
    assert config.labrecorder.port == 22345


def test_build_run_id_is_bids_like() -> None:
    assert (
        build_run_id("P001", "S002", "sentence", 3)
        == "sub-P001_ses-S002_task-sentence_run-003"
    )


@pytest.mark.parametrize("value", ["P-001", "P 001", "김001", ""])
def test_bids_label_rejects_unsafe_values(value: str) -> None:
    with pytest.raises(ValueError):
        validate_bids_label(value, "participant")
