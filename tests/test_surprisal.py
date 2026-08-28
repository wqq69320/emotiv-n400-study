from pathlib import Path

import pandas as pd

from brainviz_study.surprisal import (
    SurprisalConfig,
    build_scoring_stimuli,
    split_target_particle,
    target_token_indices,
)


def _config(tmp_path: Path, stimuli_path: Path) -> SurprisalConfig:
    return SurprisalConfig(
        path=tmp_path / "config.toml",
        stimuli_path=stimuli_path,
        model_ready_path=tmp_path / "model.tsv",
        expected_main_trials=4,
        model_id="example/base",
        revision="abc123",
        device="cpu",
        dtype="float32",
        batch_size=2,
        scoring_output_root=tmp_path / "scores",
        continuation_prefix=" ",
        log_base="natural",
        analysis_output_root=tmp_path / "analysis",
        random_seed=1,
        item_folds=2,
        ridge_alpha=1.0,
        permutations=10,
    )


def test_build_scoring_stimuli_reconstructs_exact_context_and_target(tmp_path: Path) -> None:
    path = tmp_path / "stimuli.csv"
    pd.DataFrame(
        [
            {
                "trial_id": "practice",
                "item_id": "practice",
                "condition": "PRACTICE",
                "segments": "학생은|책을|읽었다.",
                "target_position": 2,
                "target_word": "책을",
                "presentation_order": 1,
                "is_practice": True,
            },
            *[
                {
                    "trial_id": f"trial-{condition}",
                    "item_id": "item-01",
                    "condition": condition,
                    "segments": f"농부는|밭에서|{target}|캤다.",
                    "target_position": 3,
                    "target_word": target,
                    "presentation_order": index + 2,
                    "is_practice": False,
                }
                for index, (condition, target) in enumerate(
                    zip(
                        ("SET_A", "SET_B", "SET_C", "SET_D"),
                        ("돌을", "돌이", "고구마가", "고구마를"),
                        strict=True,
                    )
                )
            ],
        ]
    ).to_csv(path, index=False)

    result = build_scoring_stimuli(_config(tmp_path, path))

    assert len(result) == 4
    row = result.iloc[0]
    assert row["context"] == "농부는 밭에서"
    assert row["continuation"] == " 돌을"
    assert row["full_text"] == "농부는 밭에서 돌을"
    assert row["target_stem"] == "돌"
    assert row["target_particle"] == "을"
    assert row["target_start_char"] == len("농부는 밭에서")


def test_target_token_indices_selects_only_overlapping_predicted_tokens() -> None:
    offsets = [(0, 0), (0, 3), (4, 7), (8, 10), (10, 11)]

    assert target_token_indices(offsets, target_start=7, target_end=11) == [3, 4]
    assert split_target_particle("고구마를") == ("고구마", "를")
    assert split_target_particle("예외") == ("예외", "")
