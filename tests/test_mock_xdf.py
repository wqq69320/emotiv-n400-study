import json
from pathlib import Path

import numpy as np
import pytest
import pyxdf

from brainviz_study.mock_xdf import EEG_CHANNELS, _assert_mock_destination, write_xdf
from brainviz_study.xdf_qc import channel_labels


def test_minimal_mock_xdf_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "mock" / "fixture.xdf"
    stamps = 100.0 + np.arange(16) / 128.0
    values = np.arange(16 * len(EEG_CHANNELS), dtype=float).reshape(16, -1)
    markers = [
        (100.01, json.dumps({"code": "RUN_START", "run_id": "test"})),
        (100.10, json.dumps({"code": "RUN_END", "run_id": "test"})),
    ]

    write_xdf(
        output,
        participant="TEST",
        eeg_stamps=stamps,
        eeg_values=values,
        markers=markers,
        sampling_rate_hz=128.0,
    )
    streams, header = pyxdf.load_xdf(str(output), verbose=False)

    assert header["info"]["data_classification"][0] == "SYNTHETIC_MOCK"
    eeg = next(stream for stream in streams if stream["info"]["type"][0] == "EEG")
    marker = next(stream for stream in streams if stream["info"]["type"][0] == "Markers")
    assert eeg["time_series"].shape == values.shape
    assert channel_labels(eeg) == list(EEG_CHANNELS)
    assert np.allclose(eeg["time_series"], values)
    assert marker["time_series"][0][0].startswith('{"code": "RUN_START"')


def test_mock_output_cannot_use_real_data_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="named 'mock'"):
        _assert_mock_destination(tmp_path / "data" / "sourcedata")

    _assert_mock_destination(tmp_path / "data" / "mock" / "sourcedata")
