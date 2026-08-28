import numpy as np
import pytest

from brainviz_study.preprocessing import nearest_sample_indices, select_anchor_records


def _segment(
    *,
    trial: int,
    condition: str,
    position: int,
    target_position: int,
    timestamp: float,
) -> dict:
    return {
        "code": "TARGET_ONSET" if position == target_position else "WORD_ONSET",
        "trial": trial,
        "trial_id": f"trial-{trial}",
        "item_id": f"item-{trial}",
        "condition": condition,
        "is_practice": False,
        "segment_position": position,
        "target_position": target_position,
        "segment": f"word-{position}",
        "xdf_timestamp": timestamp,
    }


def test_select_target_and_final_predicate_records() -> None:
    records = [
        _segment(
            trial=trial,
            condition="SET_A",
            position=position,
            target_position=2,
            timestamp=trial * 10 + position,
        )
        for trial in (1, 2)
        for position in (1, 2, 3, 4)
    ]

    target = select_anchor_records(records, anchor="target", conditions=("SET_A",))
    predicate = select_anchor_records(records, anchor="predicate", conditions=("SET_A",))

    assert [record["segment_position"] for record in target] == [2, 2]
    assert [record["segment_position"] for record in predicate] == [4, 4]


def test_duplicate_target_marker_is_rejected() -> None:
    record = _segment(
        trial=1,
        condition="SET_A",
        position=2,
        target_position=2,
        timestamp=1.0,
    )

    with pytest.raises(ValueError, match="중복"):
        select_anchor_records(
            [record, {**record, "xdf_timestamp": 1.1}],
            anchor="target",
            conditions=("SET_A",),
        )


def test_nearest_sample_indices_uses_closest_side() -> None:
    samples = np.asarray([0.0, 0.1, 0.2, 0.3])
    events = np.asarray([0.04, 0.16, 0.29])

    assert nearest_sample_indices(samples, events).tolist() == [0, 2, 3]
