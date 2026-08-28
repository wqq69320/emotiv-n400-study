import numpy as np
import pytest

from brainviz_study.classifier_v2 import (
    ClassificationDataset,
    FeatureSpec,
    assign_item_folds,
    build_pseudotrials,
    evaluate_crossed_participant_item,
    evaluate_loso,
    matched_factorial_permutation,
    normalize_by_participant,
)


def _synthetic_dataset() -> ClassificationDataset:
    rng = np.random.default_rng(12)
    participants = ["P001", "P002", "P003", "P004"]
    conditions = ("SET_A", "SET_B", "SET_C", "SET_D")
    X: list[list[float]] = []
    y: list[int] = []
    groups: list[str] = []
    item_ids: list[str] = []
    trial_ids: list[str] = []
    condition_rows: list[str] = []
    for participant_index, participant in enumerate(participants):
        for item_index in range(10):
            for condition in conditions:
                label = int(condition in {"SET_A", "SET_B"})
                X.append([2.5 * label + 0.05 * participant_index + rng.normal(0, 0.25)])
                y.append(label)
                groups.append(participant)
                item_ids.append(f"item-{item_index:02d}")
                trial_ids.append(f"{participant}-item-{item_index:02d}-{condition}")
                condition_rows.append(condition)
    return ClassificationDataset(
        X=np.asarray(X),
        y=np.asarray(y),
        groups=np.asarray(groups),
        item_ids=np.asarray(item_ids),
        trial_ids=np.asarray(trial_ids),
        conditions=np.asarray(condition_rows),
        feature_names=("signal",),
    )


def _fixed_spec() -> FeatureSpec:
    return FeatureSpec(
        name="test-model",
        mode="roi_mean",
        participant_normalization="none",
        c_grid=(0.01,),
        description="test",
        requires_unlabeled_batch_calibration=False,
    )


def test_participant_normalization_is_group_local() -> None:
    X = np.asarray([[1.0, 2.0], [3.0, 6.0], [10.0, 20.0], [14.0, 28.0]])
    groups = np.asarray(["P1", "P1", "P2", "P2"])

    centered = normalize_by_participant(X, groups, method="center")
    zscored = normalize_by_participant(X, groups, method="zscore")

    for participant in ("P1", "P2"):
        indices = groups == participant
        assert centered[indices].mean(axis=0) == pytest.approx([0.0, 0.0])
        assert zscored[indices].mean(axis=0) == pytest.approx([0.0, 0.0])
        assert zscored[indices].std(axis=0) == pytest.approx([1.0, 1.0])


def test_factorial_permutation_preserves_shared_stimulus_mapping() -> None:
    dataset = _synthetic_dataset()
    permuted = matched_factorial_permutation(
        dataset.y,
        dataset.item_ids,
        dataset.conditions,
        target="semantic",
        rng=np.random.default_rng(4),
    )

    for item in np.unique(dataset.item_ids):
        for condition in np.unique(dataset.conditions):
            indices = (dataset.item_ids == item) & (dataset.conditions == condition)
            assert len(np.unique(permuted[indices])) == 1
    for participant in np.unique(dataset.groups):
        indices = dataset.groups == participant
        assert np.bincount(permuted[indices], minlength=2).tolist() == [20, 20]


def test_item_folds_are_deterministic_and_balanced() -> None:
    items = np.asarray([f"item-{index:02d}" for index in range(30) for _ in range(4)])
    folds = assign_item_folds(items, n_folds=5)

    assert np.bincount(folds).tolist() == [24, 24, 24, 24, 24]
    for item in np.unique(items):
        assert len(np.unique(folds[items == item])) == 1


def test_loso_and_crossed_validation_predict_every_trial() -> None:
    dataset = _synthetic_dataset()
    spec = _fixed_spec()

    logo = evaluate_loso(dataset, spec, target="semantic", seed=2)
    crossed = evaluate_crossed_participant_item(
        dataset,
        spec,
        target="semantic",
        seed=3,
        n_item_folds=5,
    )

    assert logo.summary["macro_participant_balanced_accuracy"] > 0.95
    assert crossed.summary["macro_participant_balanced_accuracy"] > 0.95
    assert len(logo.prediction_rows) == len(dataset.y)
    assert len(crossed.prediction_rows) == len(dataset.y)
    assert len({row["trial_id"] for row in crossed.prediction_rows}) == len(dataset.y)


def test_pseudotrials_use_disjoint_chunks_within_a_repeat() -> None:
    dataset = _synthetic_dataset()
    pseudo = build_pseudotrials(
        dataset,
        trials_per_average=5,
        rng=np.random.default_rng(8),
    )

    # Each participant has 20 trials per class, yielding four averages per class.
    assert len(pseudo.y) == 4 * 2 * 4
    assert pseudo.X.shape == (32, 1)
    for participant in np.unique(pseudo.groups):
        indices = pseudo.groups == participant
        assert np.bincount(pseudo.y[indices], minlength=2).tolist() == [4, 4]
