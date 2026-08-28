import json

import numpy as np
import pytest

from brainviz_study.xdf_qc import (
    StreamSelectionError,
    analyze_marker_stream,
    headset_profile_report,
    nearest_sample_offsets,
    select_eeg_index,
    select_marker_index,
)


def make_stream(name: str, stream_type: str, data, stamps, srate: float = 0.0):
    return {
        "info": {
            "name": [name],
            "type": [stream_type],
            "channel_count": [str(np.asarray(data).shape[1])],
            "nominal_srate": [str(srate)],
            "desc": [{"channels": [{"channel": []}]}],
        },
        "time_series": np.asarray(data),
        "time_stamps": np.asarray(stamps, dtype=float),
    }


def test_stream_selection_is_deterministic() -> None:
    marker = make_stream("BrainVizMarkers", "Markers", [["RUN_START"]], [1.0])
    eeg = make_stream("EmotivDataStream-EEG", "EEG", [[1.0], [2.0]], [1.0, 1.01], 100)
    streams = [marker, eeg]

    assert select_eeg_index(streams) == 1
    assert select_marker_index(streams) == 0


def test_ambiguous_eeg_requires_manual_index() -> None:
    eeg_a = make_stream("EEG-A", "EEG", [[1.0]], [1.0], 100)
    eeg_b = make_stream("EEG-B", "EEG", [[1.0]], [1.0], 100)
    with pytest.raises(StreamSelectionError, match="--eeg-index"):
        select_eeg_index([eeg_a, eeg_b])


def test_marker_parser_supports_json_and_legacy() -> None:
    json_marker = json.dumps({"code": "TARGET_ONSET"})
    stream = make_stream(
        "markers",
        "Markers",
        [[json_marker], ["VID_START|1|1-1"]],
        [1.0, 2.0],
    )
    result = analyze_marker_stream(stream)

    assert result["code_counts"] == {"TARGET_ONSET": 1, "VID_START": 1}
    assert result["json_marker_fraction"] == 0.5


def test_nearest_sample_offsets() -> None:
    reference = np.asarray([0.0, 0.1, 0.2])
    events = np.asarray([0.02, 0.16, 0.25])

    assert np.allclose(nearest_sample_offsets(reference, events), [0.02, 0.04, 0.05])


def test_insight_profile_is_detected_from_electrodes() -> None:
    labels = [
        "Timestamp",
        "Counter",
        "Interpolate",
        "AF3",
        "T7",
        "Pz",
        "T8",
        "AF4",
        "HardwareMarker",
        "Markers",
    ]

    report = headset_profile_report(labels)

    assert report["selected"] == "insight"
    assert report["detected"] == "insight"
    assert report["preferred_srate"] == 128.0
    assert report["missing_electrodes"] == []


def test_epoc_x_profile_is_detected_from_electrodes() -> None:
    labels = [
        "AF3",
        "F7",
        "F3",
        "FC5",
        "T7",
        "P7",
        "O1",
        "O2",
        "P8",
        "T8",
        "FC6",
        "F4",
        "F8",
        "AF4",
    ]

    report = headset_profile_report(labels)

    assert report["selected"] == "epoc-x"
    assert report["preferred_srate"] == 256.0
    assert report["missing_electrodes"] == []


def test_explicit_profile_reports_missing_electrodes() -> None:
    report = headset_profile_report(["AF3", "T7", "T8", "AF4"], requested="insight")

    assert report["selected"] == "insight"
    assert report["detected"] == "unknown"
    assert report["missing_electrodes"] == ["Pz"]
