from pathlib import Path

import pytest

from brainviz_study.stimuli import load_trials, select_and_order_trials

ROOT = Path(__file__).resolve().parents[1]


def test_example_stimuli_are_valid() -> None:
    trials = load_trials(ROOT / "stimuli" / "example_timing_only.csv")
    ordered = select_and_order_trials(trials, "A")

    assert len(ordered) == 6
    assert ordered[0].is_practice
    assert ordered[0].target_segment
    assert all(trial.target_position >= 1 for trial in ordered)
    assert [trial.presentation_order for trial in ordered] == [1, 2, 3, 4, 5, 6]


def test_invalid_target_position_fails(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(
        "trial_id,item_id,list_id,condition,segments,target_position,prompt,correct_key,is_practice,presentation_order\n"
        "t1,i1,A,test,하나|둘,3,,,false,1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="target_position"):
        load_trials(path)


def test_explicit_order_does_not_depend_on_run_seed() -> None:
    trials = load_trials(ROOT / "stimuli" / "example_timing_only.csv")
    reversed_input = list(reversed(trials))

    assert [trial.trial_id for trial in select_and_order_trials(trials, "A")] == [
        trial.trial_id for trial in select_and_order_trials(reversed_input, "A")
    ]
