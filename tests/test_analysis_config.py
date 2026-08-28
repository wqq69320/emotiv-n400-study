from pathlib import Path

import pytest

from brainviz_study.analysis_config import load_analysis_config


def test_load_repository_analysis_config() -> None:
    config = load_analysis_config(Path("config/analysis.toml"))

    assert config.study.expected_main_trials == 120
    assert config.study.expected_sampling_rate_hz == 128.0
    assert config.condition_names == ("SET_A", "SET_B", "SET_C", "SET_D")
    assert [window.name for window in config.windows_for_anchor("target")] == ["n400"]
    assert [window.name for window in config.windows_for_anchor("predicate")] == ["p600"]


def test_analysis_window_must_fit_inside_epoch(tmp_path: Path) -> None:
    path = tmp_path / "analysis.toml"
    path.write_text(
        """
[study]
stimuli_path = "stimuli.csv"
derivatives_root = "derivatives"
expected_main_trials = 1
expected_sampling_rate_hz = 128

[preprocessing]
highpass_hz = 0.1
lowpass_hz = 30
reference = "average"
reject_peak_to_peak_uv = 250
flat_peak_to_peak_uv = 0.5

[epochs]
tmin_sec = -0.2
tmax_sec = 0.8
baseline_tmin_sec = -0.2
baseline_tmax_sec = 0

[windows.invalid]
anchor = "target"
tmin_sec = 0.5
tmax_sec = 1.0
channels = ["P7"]

[conditions.SET_A]
semantic_fit = "low"
grammar = "normal"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="epoch 범위"):
        load_analysis_config(path)
