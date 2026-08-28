from pathlib import Path

from brainviz_study.analysis_config import EpochConfig, ObserverAnnotationConfig
from brainviz_study.observer import (
    annotate_feature_rows,
    load_observer_events,
    observer_overlap_rows,
)


def test_load_and_map_unknown_observer_reference(tmp_path: Path) -> None:
    path = tmp_path / "observer.tsv"
    path.write_text(
        "onset\tduration\ttrial_type\tdescription\ttime_reference\tsource\n"
        "10\t0\thand_movement\t손 움직임\tobserver_timer_unknown\thuman_observer\n",
        encoding="utf-8",
    )
    events = load_observer_events(path)
    markers = [
        {"code": "DISPLAY_READY", "xdf_timestamp": 100.0},
        {"code": "RUN_START", "xdf_timestamp": 105.0},
    ]
    anchors = {
        "target": [
            {
                "xdf_timestamp": 115.2,
                "trial": 1,
                "trial_id": "trial-1",
                "item_id": "item-1",
                "condition": "SET_A",
                "segment": "단어",
            }
        ]
    }
    rows = observer_overlap_rows(
        events,
        marker_records=markers,
        anchor_records=anchors,
        epochs=EpochConfig(-0.2, 1.0, -0.2, 0.0),
        annotations=ObserverAnnotationConfig("unknown", 0.5, 1.0),
        retained={("target", "trial-1"): True},
    )

    assert {row["candidate_reference"] for row in rows} == {"run_start"}
    feature_rows = [{"anchor": "target", "trial_id": "trial-1"}]
    annotate_feature_rows(feature_rows, rows)
    assert feature_rows[0]["observer_overlap_run_start"] is True
    assert feature_rows[0]["observer_event_types_run_start"] == "hand_movement"


def test_map_observer_time_zero_to_block_start(tmp_path: Path) -> None:
    path = tmp_path / "observer.tsv"
    path.write_text(
        "onset\tduration\ttrial_type\tdescription\ttime_reference\tsource\n"
        "10\t1\tbody_movement\t상체 움직임\tblock_start\tvideo_coding\n",
        encoding="utf-8",
    )
    rows = observer_overlap_rows(
        load_observer_events(path),
        marker_records=[{"code": "BLOCK_START", "xdf_timestamp": 100.0}],
        anchor_records={
            "target": [
                {
                    "xdf_timestamp": 110.2,
                    "trial": 1,
                    "trial_id": "trial-1",
                    "condition": "SET_A",
                }
            ]
        },
        epochs=EpochConfig(-0.2, 1.0, -0.2, 0.0),
        annotations=ObserverAnnotationConfig("block_start", 0.5, 1.0, 0.05),
        retained={("target", "trial-1"): True},
    )

    assert len(rows) == 1
    assert rows[0]["candidate_reference"] == "block_start"
