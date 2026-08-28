import numpy as np
import pandas as pd

from brainviz_study.surprisal_analysis import (
    build_eeg_surprisal_dataset,
    cross_validated_predictions,
    evaluate_incremental_item_cv,
    fit_participant_slopes,
    participant_slope_statistics,
    run_surprisal_permutation_test,
)


def _synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    score_rows = []
    eeg_rows = []
    conditions = ("SET_A", "SET_B", "SET_C", "SET_D")
    for item_index in range(12):
        for condition_index, condition in enumerate(conditions):
            trial_id = f"trial-{item_index:02d}-{condition}"
            semantic = int(condition in {"SET_A", "SET_B"})
            grammar = int(condition in {"SET_B", "SET_C"})
            score = 3.0 + 0.7 * semantic + 0.15 * grammar + rng.normal(0, 0.35)
            score_rows.append(
                {
                    "trial_id": trial_id,
                    "item_id": f"item-{item_index:02d}",
                    "condition": condition,
                    "presentation_order": item_index * 4 + condition_index + 1,
                    "target": "단어를" if not grammar else "단어가",
                    "target_stem": "단어",
                    "target_particle": "를" if not grammar else "가",
                    "target_char_count": 3,
                    "context_char_count": 8 + item_index % 3,
                    "target_token_count": 2 + item_index % 2,
                    "surprisal_nats": score,
                    "surprisal_bits": score / np.log(2),
                    "mean_token_surprisal_nats": score / (2 + item_index % 2),
                }
            )
            for participant_index in range(6):
                amplitude = (
                    -1.4 * score
                    + 0.4 * semantic
                    + 0.2 * grammar
                    + participant_index * 0.15
                    + rng.normal(0, 0.35)
                )
                eeg_rows.append(
                    {
                        "participant": f"P{participant_index + 1:03d}",
                        "trial_id": trial_id,
                        "item_id": f"item-{item_index:02d}",
                        "condition": condition,
                        "anchor": "target",
                        "window": "n400",
                        "amplitude_uv": amplitude,
                        "semantic_fit_low": semantic,
                        "grammar_violation": grammar,
                        "model_eligible": True,
                    }
                )
    return pd.DataFrame(eeg_rows), pd.DataFrame(score_rows)


def test_participant_level_surprisal_model_recovers_negative_slopes() -> None:
    eeg, scores = _synthetic_tables()
    dataset = build_eeg_surprisal_dataset(eeg, scores)

    slopes = fit_participant_slopes(dataset, item_fixed_effects=True)
    summary = participant_slope_statistics(slopes["surprisal_slope_uv_per_sd"])

    assert len(dataset) == 12 * 4 * 6
    assert slopes["full_rank"].all()
    assert (slopes["surprisal_slope_uv_per_sd"] < 0).all()
    assert summary["negative_slope_count"] == 6
    assert summary["exact_sign_flip_p_two_sided"] == 0.03125


def test_held_out_item_cv_and_permutation_are_deterministic() -> None:
    eeg, scores = _synthetic_tables()
    dataset = build_eeg_surprisal_dataset(eeg, scores)

    report, predictions, x_base, y, folds = evaluate_incremental_item_cv(
        dataset,
        item_folds=3,
        alpha=1.0,
    )
    permutation, null = run_surprisal_permutation_test(
        dataset,
        x_base=x_base,
        y=y,
        folds=folds,
        base_rmse=report["base"]["rmse_uv"],
        observed_delta_rmse=report["delta_rmse_uv"],
        alpha=1.0,
        permutations=20,
        seed=7,
    )

    assert predictions["prediction_plus_surprisal_uv"].notna().all()
    assert report["delta_rmse_uv"] > 0
    assert len(null) == 20
    assert 0 < permutation["p_value_one_sided"] <= 1


def test_cross_validated_predictions_rejects_incompatible_shapes() -> None:
    with np.testing.assert_raises(ValueError):
        cross_validated_predictions(
            np.ones((3, 2)),
            np.ones(2),
            np.zeros(3),
            alpha=1.0,
        )
