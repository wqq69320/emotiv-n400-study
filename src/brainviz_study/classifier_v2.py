from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .analysis_config import AnalysisConfig, MeasurementWindow, load_analysis_config
from .result_statistics import exact_sign_flip_pvalue, permutation_pvalue
from .results_report import ParticipantBundle, _discover_bundles


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    mode: str
    participant_normalization: str
    c_grid: tuple[float, ...]
    description: str
    requires_unlabeled_batch_calibration: bool


@dataclass(frozen=True)
class ClassificationDataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    item_ids: np.ndarray
    trial_ids: np.ndarray
    conditions: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationResult:
    summary: dict[str, Any]
    fold_rows: list[dict[str, Any]]
    prediction_rows: list[dict[str, Any]]


PRIMARY_MODEL = "roi_mean_uncalibrated"
C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)
FEATURE_SPECS = (
    FeatureSpec(
        name=PRIMARY_MODEL,
        mode="roi_mean",
        participant_normalization="none",
        c_grid=(0.001,),
        description="One prespecified ROI-window mean; no target-participant calibration",
        requires_unlabeled_batch_calibration=False,
    ),
    FeatureSpec(
        name="roi_mean_batch_centered",
        mode="roi_mean",
        participant_normalization="center",
        c_grid=(0.001,),
        description="One prespecified ROI-window mean centered within each participant",
        requires_unlabeled_batch_calibration=True,
    ),
    FeatureSpec(
        name="roi_time_bins_batch_zscore_nested",
        mode="roi_time_bins",
        participant_normalization="zscore",
        c_grid=C_GRID,
        description="ROI mean in four time bins with participant z-scoring and nested C",
        requires_unlabeled_batch_calibration=True,
    ),
    FeatureSpec(
        name="all_channel_bins_batch_zscore_nested",
        mode="all_channel_time_bins",
        participant_normalization="zscore",
        c_grid=C_GRID,
        description="Four bins for every channel with participant z-scoring and nested C",
        requires_unlabeled_batch_calibration=True,
    ),
)
TARGET_DEFINITIONS = {
    "semantic": {
        "window": "n400",
        "positive_class": "low semantic fit",
        "positive_conditions": ("SET_A", "SET_B"),
    },
    "grammar": {
        "window": "p600",
        "positive_class": "grammar violation",
        "positive_conditions": ("SET_B", "SET_C"),
    },
}


def _safe_roc_auc(y_true: np.ndarray, probability: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(roc_auc_score(y_true, probability))


def _window_for_target(config: AnalysisConfig, target: str) -> MeasurementWindow:
    if target not in TARGET_DEFINITIONS:
        raise ValueError(f"지원하지 않는 classifier target: {target}")
    name = str(TARGET_DEFINITIONS[target]["window"])
    matches = [window for window in config.windows if window.name == name]
    if len(matches) != 1:
        raise ValueError(f"{target} target의 window를 하나로 확정할 수 없습니다: {name}")
    return matches[0]


def _time_masks(
    times: np.ndarray,
    window: MeasurementWindow,
) -> list[tuple[float, float, np.ndarray]]:
    edges = np.linspace(window.tmin_sec, window.tmax_sec, 5)
    masks: list[tuple[float, float, np.ndarray]] = []
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        if index == len(edges) - 2:
            mask = (times >= left) & (times <= right)
        else:
            mask = (times >= left) & (times < right)
        if not mask.any():
            raise ValueError(f"비어 있는 classifier time bin: {left}-{right} sec")
        masks.append((float(left), float(right), mask))
    return masks


def _extract_epoch_features(
    epochs: Any,
    window: MeasurementWindow,
    *,
    mode: str,
) -> tuple[np.ndarray, tuple[str, ...]]:
    data_uv = epochs.get_data(copy=False) * 1e6
    available_roi = [channel for channel in window.channels if channel in epochs.ch_names]
    if not available_roi:
        raise ValueError(f"{window.name} ROI channel이 epoch에 없습니다: {window.channels}")
    roi_indices = [epochs.ch_names.index(channel) for channel in available_roi]
    full_mask = (epochs.times >= window.tmin_sec) & (epochs.times <= window.tmax_sec)

    if mode == "roi_mean":
        values = data_uv[:, roi_indices][:, :, full_mask].mean(axis=(1, 2))
        return values[:, None], (
            f"ROI({','.join(available_roi)})_{int(window.tmin_sec * 1000)}-"
            f"{int(window.tmax_sec * 1000)}ms",
        )

    masks = _time_masks(epochs.times, window)
    if mode == "roi_time_bins":
        values = [data_uv[:, roi_indices][:, :, mask].mean(axis=(1, 2)) for _, _, mask in masks]
        names = tuple(
            f"ROI({','.join(available_roi)})_{int(left * 1000)}-{int(right * 1000)}ms"
            for left, right, _ in masks
        )
        return np.column_stack(values), names

    if mode == "all_channel_time_bins":
        values = [data_uv[:, :, mask].mean(axis=2) for _, _, mask in masks]
        names = tuple(
            f"{channel}_{int(left * 1000)}-{int(right * 1000)}ms"
            for left, right, _ in masks
            for channel in epochs.ch_names
        )
        return np.concatenate(values, axis=1), names

    raise ValueError(f"지원하지 않는 feature mode: {mode}")


def normalize_by_participant(
    X: np.ndarray,
    groups: np.ndarray,
    *,
    method: str,
) -> np.ndarray:
    values = np.asarray(X, dtype=float).copy()
    if method == "none":
        return values
    if method not in {"center", "zscore"}:
        raise ValueError(f"지원하지 않는 participant normalization: {method}")
    for participant in np.unique(groups):
        indices = np.flatnonzero(groups == participant)
        values[indices] -= values[indices].mean(axis=0, keepdims=True)
        if method == "zscore":
            scale = values[indices].std(axis=0, ddof=0, keepdims=True)
            scale[scale < 1e-12] = 1.0
            values[indices] /= scale
    return values


def build_classification_dataset(
    bundles: list[ParticipantBundle],
    config: AnalysisConfig,
    *,
    target: str,
    spec: FeatureSpec,
) -> ClassificationDataset:
    window = _window_for_target(config, target)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    item_ids: list[str] = []
    trial_ids: list[str] = []
    conditions: list[str] = []
    feature_names: tuple[str, ...] | None = None
    positive_conditions = TARGET_DEFINITIONS[target]["positive_conditions"]

    for bundle in bundles:
        epochs = bundle.epochs[window.anchor]
        participant_features, participant_names = _extract_epoch_features(
            epochs,
            window,
            mode=spec.mode,
        )
        if feature_names is None:
            feature_names = participant_names
        elif feature_names != participant_names:
            raise ValueError("참가자 간 classifier feature 구성이 다릅니다.")
        participant_conditions = epochs.metadata["condition"].astype(str).to_numpy()
        features.append(participant_features)
        labels.append(np.isin(participant_conditions, positive_conditions).astype(int))
        groups.append(np.repeat(bundle.participant, len(epochs)))
        item_ids.extend(epochs.metadata["item_id"].astype(str).tolist())
        trial_ids.extend(epochs.metadata["trial_id"].astype(str).tolist())
        conditions.extend(participant_conditions.tolist())

    if feature_names is None:
        raise ValueError("classifier epoch이 없습니다.")
    group_array = np.concatenate(groups)
    X = normalize_by_participant(
        np.concatenate(features),
        group_array,
        method=spec.participant_normalization,
    )
    return ClassificationDataset(
        X=X,
        y=np.concatenate(labels),
        groups=group_array,
        item_ids=np.asarray(item_ids),
        trial_ids=np.asarray(trial_ids),
        conditions=np.asarray(conditions),
        feature_names=feature_names,
    )


def _model(*, C: float, seed: int) -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=5_000,
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )


def _inner_score(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    C: float,
    seed: int,
) -> float:
    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut

    fold_scores: list[float] = []
    estimator = _model(C=C, seed=seed)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        fitted = clone(estimator).fit(X[train], y[train])
        predicted = fitted.predict(X[test])
        fold_scores.append(float(balanced_accuracy_score(y[test], predicted)))
    return float(np.mean(fold_scores))


def select_regularization(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    c_grid: tuple[float, ...],
    seed: int,
) -> tuple[float, list[dict[str, float]]]:
    if not c_grid:
        raise ValueError("C grid가 비어 있습니다.")
    if len(c_grid) == 1:
        return c_grid[0], [{"C": c_grid[0], "inner_macro_balanced_accuracy": math.nan}]
    scores = [
        {
            "C": C,
            "inner_macro_balanced_accuracy": _inner_score(
                X,
                y,
                groups,
                C=C,
                seed=seed,
            ),
        }
        for C in c_grid
    ]
    best_score = max(row["inner_macro_balanced_accuracy"] for row in scores)
    selected = min(
        row["C"] for row in scores if row["inner_macro_balanced_accuracy"] >= best_score - 1e-12
    )
    return float(selected), scores


def _participant_performance_statistics(values: np.ndarray) -> dict[str, Any]:
    from scipy import stats

    scores = np.asarray(values, dtype=float)
    if scores.size == 0:
        raise ValueError("participant classifier score가 없습니다.")
    n = int(scores.size)
    mean = float(scores.mean())
    sd = float(scores.std(ddof=1)) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    if n > 1:
        critical = float(stats.t.ppf(0.975, df=n - 1))
        interval = [mean - critical * se, mean + critical * se]
    else:
        interval = [math.nan, math.nan]
    return {
        "n_participants": n,
        "mean_balanced_accuracy": mean,
        "sd_balanced_accuracy": sd,
        "t_interval_95": [float(interval[0]), float(interval[1])],
        "exact_sign_flip_p_vs_chance": exact_sign_flip_pvalue(scores - 0.5),
        "participants_above_chance": int(np.sum(scores > 0.5)),
        "minimum_balanced_accuracy": float(scores.min()),
        "maximum_balanced_accuracy": float(scores.max()),
    }


def _summarize_predictions(
    dataset: ClassificationDataset,
    probability: np.ndarray,
    *,
    target: str,
    model_name: str,
    validation: str,
    selected_c: dict[str, list[float]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    predicted = (probability >= 0.5).astype(int)
    fold_rows: list[dict[str, Any]] = []
    for participant in np.unique(dataset.groups):
        indices = np.flatnonzero(dataset.groups == participant)
        fold_rows.append(
            {
                "target": target,
                "model": model_name,
                "validation": validation,
                "held_out_participant": str(participant),
                "n_test_trials": int(len(indices)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(dataset.y[indices], predicted[indices])
                ),
                "roc_auc": _safe_roc_auc(dataset.y[indices], probability[indices]),
                "macro_f1": float(
                    f1_score(dataset.y[indices], predicted[indices], average="macro")
                ),
                "selected_c": ",".join(
                    f"{value:g}" for value in selected_c.get(str(participant), [])
                ),
            }
        )
    fold_scores = np.asarray([row["balanced_accuracy"] for row in fold_rows])
    summary = {
        "target": target,
        "positive_class": TARGET_DEFINITIONS[target]["positive_class"],
        "model": model_name,
        "validation": validation,
        "n_participants": len(fold_rows),
        "n_trials": int(len(dataset.y)),
        "n_features": int(dataset.X.shape[1]),
        "feature_names": list(dataset.feature_names),
        "macro_participant_balanced_accuracy": float(fold_scores.mean()),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(dataset.y, predicted)),
        "pooled_roc_auc": _safe_roc_auc(dataset.y, probability),
        "pooled_macro_f1": float(f1_score(dataset.y, predicted, average="macro")),
        "participant_inference": _participant_performance_statistics(fold_scores),
        "folds": fold_rows,
    }
    prediction_rows = [
        {
            "target": target,
            "model": model_name,
            "validation": validation,
            "participant": str(participant),
            "trial_id": str(trial_id),
            "item_id": str(item_id),
            "condition": str(condition),
            "true_label": int(label),
            "probability_positive": float(score),
            "predicted_label": int(prediction),
        }
        for participant, trial_id, item_id, condition, label, score, prediction in zip(
            dataset.groups,
            dataset.trial_ids,
            dataset.item_ids,
            dataset.conditions,
            dataset.y,
            probability,
            predicted,
            strict=True,
        )
    ]
    return summary, fold_rows, prediction_rows


def evaluate_loso(
    dataset: ClassificationDataset,
    spec: FeatureSpec,
    *,
    target: str,
    seed: int,
) -> EvaluationResult:
    from sklearn.base import clone
    from sklearn.model_selection import LeaveOneGroupOut

    probability = np.zeros(len(dataset.y), dtype=float)
    selected_c: dict[str, list[float]] = {}
    for fold_index, (train, test) in enumerate(
        LeaveOneGroupOut().split(dataset.X, dataset.y, dataset.groups)
    ):
        participant = str(np.unique(dataset.groups[test])[0])
        C, _ = select_regularization(
            dataset.X[train],
            dataset.y[train],
            dataset.groups[train],
            c_grid=spec.c_grid,
            seed=seed + fold_index,
        )
        fitted = clone(_model(C=C, seed=seed + fold_index)).fit(dataset.X[train], dataset.y[train])
        probability[test] = fitted.predict_proba(dataset.X[test])[:, 1]
        selected_c[participant] = [C]
    summary, folds, predictions = _summarize_predictions(
        dataset,
        probability,
        target=target,
        model_name=spec.name,
        validation="nested_leave_one_participant_out",
        selected_c=selected_c,
    )
    summary["feature_spec"] = asdict(spec)
    summary["selected_c_by_participant"] = selected_c
    return EvaluationResult(summary, folds, predictions)


def assign_item_folds(item_ids: np.ndarray, *, n_folds: int = 5) -> np.ndarray:
    unique_items = sorted(set(np.asarray(item_ids).astype(str)))
    if len(unique_items) < n_folds:
        raise ValueError(f"item 수가 fold 수보다 작습니다: {len(unique_items)} < {n_folds}")
    mapping = {item: index % n_folds for index, item in enumerate(unique_items)}
    return np.asarray([mapping[str(item)] for item in item_ids], dtype=int)


def evaluate_crossed_participant_item(
    dataset: ClassificationDataset,
    spec: FeatureSpec,
    *,
    target: str,
    seed: int,
    n_item_folds: int = 5,
) -> EvaluationResult:
    from sklearn.base import clone

    item_folds = assign_item_folds(dataset.item_ids, n_folds=n_item_folds)
    probability = np.full(len(dataset.y), np.nan, dtype=float)
    selected_c: dict[str, list[float]] = {
        str(participant): [] for participant in np.unique(dataset.groups)
    }
    fold_index = 0
    for participant in np.unique(dataset.groups):
        for item_fold in range(n_item_folds):
            test = (dataset.groups == participant) & (item_folds == item_fold)
            train = (dataset.groups != participant) & (item_folds != item_fold)
            if not test.any() or len(np.unique(dataset.y[test])) < 2:
                raise ValueError(
                    f"crossed test fold가 비었거나 class가 하나입니다: {participant}/{item_fold}"
                )
            C, _ = select_regularization(
                dataset.X[train],
                dataset.y[train],
                dataset.groups[train],
                c_grid=spec.c_grid,
                seed=seed + fold_index,
            )
            fitted = clone(_model(C=C, seed=seed + fold_index)).fit(
                dataset.X[train], dataset.y[train]
            )
            probability[test] = fitted.predict_proba(dataset.X[test])[:, 1]
            selected_c[str(participant)].append(C)
            fold_index += 1
    if not np.isfinite(probability).all():
        raise RuntimeError("crossed participant-item prediction이 모든 trial을 덮지 못했습니다.")
    summary, folds, predictions = _summarize_predictions(
        dataset,
        probability,
        target=target,
        model_name=spec.name,
        validation=f"crossed_participant_and_{n_item_folds}_item_folds",
        selected_c=selected_c,
    )
    summary["feature_spec"] = asdict(spec)
    summary["item_folds"] = n_item_folds
    summary["train_rule"] = "exclude held-out participant and held-out item fold"
    summary["selected_c_by_participant_item_fold"] = selected_c
    return EvaluationResult(summary, folds, predictions)


def matched_factorial_permutation(
    labels: np.ndarray,
    item_ids: np.ndarray,
    conditions: np.ndarray,
    *,
    target: str,
    rng: np.random.Generator,
) -> np.ndarray:
    permuted = np.asarray(labels, dtype=int).copy()
    condition_array = np.asarray(conditions).astype(str)
    item_array = np.asarray(item_ids).astype(str)
    if target == "semantic":
        strata = np.where(np.isin(condition_array, ("SET_A", "SET_D")), "normal", "violation")
    elif target == "grammar":
        strata = np.where(np.isin(condition_array, ("SET_A", "SET_B")), "low", "high")
    else:
        raise ValueError(target)
    units = sorted(set(zip(item_array.tolist(), strata.tolist(), strict=True)))
    for item, stratum in units:
        indices = (item_array == item) & (strata == stratum)
        if rng.integers(0, 2):
            permuted[indices] = 1 - permuted[indices]
    return permuted


def item_pair_permutation_test(
    dataset: ClassificationDataset,
    spec: FeatureSpec,
    *,
    target: str,
    observed: float,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    if len(spec.c_grid) != 1:
        raise ValueError("item-pair permutation은 고정 C model에만 사용합니다.")
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations, dtype=float)
    for index in range(permutations):
        permuted = matched_factorial_permutation(
            dataset.y,
            dataset.item_ids,
            dataset.conditions,
            target=target,
            rng=rng,
        )
        result = evaluate_loso(
            replace(dataset, y=permuted),
            spec,
            target=target,
            seed=seed + index + 1,
        )
        null[index] = result.summary["macro_participant_balanced_accuracy"]
    return {
        "method": "factorial-pair label flips shared across participants within item",
        "permutations": permutations,
        "observed_macro_participant_balanced_accuracy": observed,
        "p_value": permutation_pvalue(observed, null),
        "null_mean": float(null.mean()),
        "null_interval_95": [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))],
        "null_values": null.tolist(),
    }


def build_pseudotrials(
    dataset: ClassificationDataset,
    *,
    trials_per_average: int,
    rng: np.random.Generator,
) -> ClassificationDataset:
    if trials_per_average <= 1:
        raise ValueError("pseudo-trial average 크기는 2 이상이어야 합니다.")
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    trial_ids: list[str] = []
    for participant in np.unique(dataset.groups):
        for label in (0, 1):
            indices = np.flatnonzero((dataset.groups == participant) & (dataset.y == label))
            indices = rng.permutation(indices)
            count = len(indices) // trials_per_average
            usable = indices[: count * trials_per_average]
            for pseudo_index, chunk in enumerate(usable.reshape(count, trials_per_average)):
                features.append(dataset.X[chunk].mean(axis=0))
                labels.append(label)
                groups.append(str(participant))
                trial_ids.append(f"{participant}-class{label}-pseudo{pseudo_index:03d}")
    return ClassificationDataset(
        X=np.stack(features),
        y=np.asarray(labels, dtype=int),
        groups=np.asarray(groups),
        item_ids=np.repeat("mixed-items", len(labels)),
        trial_ids=np.asarray(trial_ids),
        conditions=np.repeat("pseudo-trial", len(labels)),
        feature_names=dataset.feature_names,
    )


def pseudotrial_benchmark(
    dataset: ClassificationDataset,
    spec: FeatureSpec,
    *,
    target: str,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for trials_per_average in (5, 10):
        scores: list[float] = []
        counts: list[int] = []
        for repeat_index in range(repeats):
            pseudo = build_pseudotrials(
                dataset,
                trials_per_average=trials_per_average,
                rng=rng,
            )
            result = evaluate_loso(
                pseudo,
                spec,
                target=target,
                seed=seed + repeat_index,
            )
            scores.append(result.summary["macro_participant_balanced_accuracy"])
            counts.append(len(pseudo.y))
        values = np.asarray(scores)
        output[str(trials_per_average)] = {
            "trials_per_average": trials_per_average,
            "repeats": repeats,
            "pseudo_trials_per_repeat": int(np.median(counts)),
            "median_macro_participant_balanced_accuracy": float(np.median(values)),
            "mean_macro_participant_balanced_accuracy": float(values.mean()),
            "interval_10_90": [float(np.quantile(values, 0.1)), float(np.quantile(values, 0.9))],
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "scores": values.tolist(),
        }
    return output


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"출력할 TSV 행이 없습니다: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _plot_benchmark(report: dict[str, Any], output_root: Path) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"semantic": "#1F77B4", "grammar": "#D55E00"}
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    short_names = {
        "roi_mean_uncalibrated": "ROI mean\nno calibration",
        "roi_mean_batch_centered": "ROI mean\nbatch centered",
        "roi_time_bins_batch_zscore_nested": "ROI 4 bins\nbatch z-score",
        "all_channel_bins_batch_zscore_nested": "All 56\nbatch z-score",
    }
    rng = np.random.default_rng(23)

    for axis, target in zip(axes[0], ("semantic", "grammar"), strict=True):
        models = report["targets"][target]["models"]
        names = list(models)
        means = [models[name]["macro_participant_balanced_accuracy"] for name in names]
        positions = np.arange(len(names))
        axis.bar(positions, means, color=colors[target], alpha=0.78, width=0.68)
        for index, name in enumerate(names):
            values = [row["balanced_accuracy"] for row in models[name]["folds"]]
            jitter = rng.uniform(-0.09, 0.09, size=len(values))
            axis.scatter(index + jitter, values, color="#202124", s=24, zorder=3)
        axis.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
        axis.set_xticks(positions, [short_names[name] for name in names], fontsize=8)
        axis.set_ylim(0.3, 0.85)
        axis.set_ylabel("Balanced accuracy")
        axis.set_title(f"{target.title()} single-trial LOSO", loc="left", weight="bold")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)

    crossed_axis = axes[1, 0]
    positions = np.arange(2)
    width = 0.34
    for target_index, target in enumerate(("semantic", "grammar")):
        primary = report["targets"][target]["models"][PRIMARY_MODEL]
        crossed = report["targets"][target]["crossed_participant_item"]
        crossed_axis.bar(
            positions + (target_index - 0.5) * width,
            [
                primary["macro_participant_balanced_accuracy"],
                crossed["macro_participant_balanced_accuracy"],
            ],
            width,
            label=target.title(),
            color=colors[target],
        )
    crossed_axis.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    crossed_axis.set_xticks(positions, ["New participant", "New participant + item"])
    crossed_axis.set_ylim(0.3, 0.85)
    crossed_axis.set_ylabel("Macro participant balanced accuracy")
    crossed_axis.set_title("Generalization stress test", loc="left", weight="bold")
    crossed_axis.legend(frameon=False)
    crossed_axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)

    pseudo_axis = axes[1, 1]
    pseudo_models = (PRIMARY_MODEL, "roi_mean_batch_centered")
    for target in ("semantic", "grammar"):
        for model_index, model_name in enumerate(pseudo_models):
            single = report["targets"][target]["models"][model_name]
            pseudo = report["targets"][target]["pseudotrials"][model_name]
            x = np.asarray([1, 5, 10])
            y = np.asarray(
                [
                    single["macro_participant_balanced_accuracy"],
                    pseudo["5"]["median_macro_participant_balanced_accuracy"],
                    pseudo["10"]["median_macro_participant_balanced_accuracy"],
                ]
            )
            low = np.asarray(
                [
                    y[0],
                    pseudo["5"]["interval_10_90"][0],
                    pseudo["10"]["interval_10_90"][0],
                ]
            )
            high = np.asarray(
                [
                    y[0],
                    pseudo["5"]["interval_10_90"][1],
                    pseudo["10"]["interval_10_90"][1],
                ]
            )
            calibration = "no calibration" if model_index == 0 else "batch centered"
            pseudo_axis.errorbar(
                x,
                y,
                yerr=np.vstack((y - low, high - y)),
                marker="o",
                capsize=4,
                linewidth=2,
                linestyle="-" if model_index == 0 else ":",
                color=colors[target],
                label=f"{target.title()} ({calibration})",
            )
    pseudo_axis.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    pseudo_axis.set_xticks([1, 5, 10])
    pseudo_axis.set_ylim(0.3, 0.9)
    pseudo_axis.set_xlabel("Trials averaged per pseudo-trial")
    pseudo_axis.set_ylabel("Macro participant balanced accuracy")
    pseudo_axis.set_title("SNR sensitivity", loc="left", weight="bold")
    pseudo_axis.legend(frameon=False)
    pseudo_axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)

    figure.suptitle("BrainViz classifier V2: post-hoc exploratory benchmark", fontsize=15)
    figure.tight_layout()
    png = output_root / "classifier_v2_benchmark.png"
    svg = output_root / "classifier_v2_benchmark.svg"
    figure.savefig(png, dpi=180)
    figure.savefig(svg)
    plt.close(figure)
    return {"png": str(png), "svg": str(svg)}


def _build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Classifier V2 탐색 벤치마크",
        "",
        "> 이 분석은 observed-v001 결과를 확인한 뒤 설계한 post-hoc 최적화입니다. "
        "독립 검증자료의 confirmatory 결과가 아닙니다.",
        "",
        f"- 참가자: {', '.join(report['participants'])} (n={report['n_participants']})",
        f"- 주 모델: `{PRIMARY_MODEL}`",
        "- 주 모델은 새 참가자 calibration을 사용하지 않습니다.",
        "- batch-centered 비교 모델만 라벨 없는 전체 session으로 참가자 평균을 추정합니다.",
        "",
        "## Single-trial nested LOSO",
        "",
        "| Target | Model | Features | Macro BA | Pooled AUC | Participant p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for target in ("semantic", "grammar"):
        for name, model in report["targets"][target]["models"].items():
            lines.append(
                f"| {target} | `{name}` | {model['n_features']} | "
                f"{model['macro_participant_balanced_accuracy']:.3f} | "
                f"{model['pooled_roc_auc']:.3f} | "
                f"{model['participant_inference']['exact_sign_flip_p_vs_chance']:.3f} |"
            )
    lines.extend(["", "## 주 모델 검증", ""])
    for target in ("semantic", "grammar"):
        values = report["targets"][target]
        primary = values["models"][PRIMARY_MODEL]
        crossed = values["crossed_participant_item"]
        permutation = values["item_pair_permutation"]
        lines.extend(
            [
                f"- **{target}:** participant-only macro BA "
                f"{primary['macro_participant_balanced_accuracy']:.3f}; "
                "participant p="
                f"{primary['participant_inference']['exact_sign_flip_p_vs_chance']:.3f}; "
                f"item-pair permutation p={permutation['p_value']:.3f}",
                f"- **{target} crossed participant+item:** macro BA "
                f"{crossed['macro_participant_balanced_accuracy']:.3f}; "
                "participant p="
                f"{crossed['participant_inference']['exact_sign_flip_p_vs_chance']:.3f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Pseudo-trial SNR 분석",
            "",
            "| Target | Calibration | Trials averaged | Median macro BA | 10-90% interval |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for target in ("semantic", "grammar"):
        for model_name in (PRIMARY_MODEL, "roi_mean_batch_centered"):
            calibration = "none" if model_name == PRIMARY_MODEL else "batch centered"
            for size in ("5", "10"):
                values = report["targets"][target]["pseudotrials"][model_name][size]
                lines.append(
                    f"| {target} | {calibration} | {size} | "
                    f"{values['median_macro_participant_balanced_accuracy']:.3f} | "
                    f"{values['interval_10_90'][0]:.3f}-{values['interval_10_90'][1]:.3f} |"
                )
    lines.extend(
        [
            "",
            "## 해석 경계",
            "",
            "- macro BA와 participant sign-flip을 인구 일반화의 주 기준으로 사용합니다.",
            "- item-pair permutation은 현재 여섯 참가자 안의 trial/stimulus 연관성 검정입니다.",
            "- pseudo-trial 반복은 같은 원 trial을 반복 간 재사용하므로 "
            "독립 표본 수로 세지 않습니다.",
            "- 모든 참가자가 같은 자극 순서를 본 한계는 모델 최적화로 제거할 수 없습니다.",
            "",
        ]
    )
    return "\n".join(lines)


def run_classifier_v2(
    *,
    config: AnalysisConfig,
    model_ready_path: str | Path,
    output_root: str | Path,
    data_kind: str,
    permutations: int = 1_000,
    pseudotrial_repeats: int = 200,
    overwrite: bool = False,
) -> dict[str, Any]:
    if data_kind not in {"observed", "synthetic_mock"}:
        raise ValueError(f"지원하지 않는 data kind: {data_kind}")
    if permutations <= 0 or pseudotrial_repeats <= 0:
        raise ValueError("permutations/repeats는 1 이상이어야 합니다.")
    destination = Path(output_root).expanduser().resolve()
    metrics_path = destination / "classifier_v2_metrics.json"
    if metrics_path.exists() and not overwrite:
        raise FileExistsError(f"기존 classifier V2 결과를 덮어쓰지 않습니다: {metrics_path}")
    destination.mkdir(parents=True, exist_ok=True)
    model_ready = Path(model_ready_path).expanduser().resolve()
    bundles = _discover_bundles(
        config,
        data_kind=data_kind,
        model_ready_path=model_ready,
    )
    participants = [bundle.participant for bundle in bundles]
    primary_spec = next(spec for spec in FEATURE_SPECS if spec.name == PRIMARY_MODEL)
    targets: dict[str, Any] = {}
    all_fold_rows: list[dict[str, Any]] = []
    all_prediction_rows: list[dict[str, Any]] = []

    for target_index, target in enumerate(("semantic", "grammar")):
        models: dict[str, Any] = {}
        datasets: dict[str, ClassificationDataset] = {}
        primary_dataset: ClassificationDataset | None = None
        for spec_index, spec in enumerate(FEATURE_SPECS):
            dataset = build_classification_dataset(
                bundles,
                config,
                target=target,
                spec=spec,
            )
            result = evaluate_loso(
                dataset,
                spec,
                target=target,
                seed=20260828 + target_index * 100 + spec_index,
            )
            models[spec.name] = result.summary
            datasets[spec.name] = dataset
            all_fold_rows.extend(result.fold_rows)
            all_prediction_rows.extend(result.prediction_rows)
            if spec.name == PRIMARY_MODEL:
                primary_dataset = dataset
        if primary_dataset is None:
            raise RuntimeError("primary classifier dataset을 만들지 못했습니다.")
        crossed = evaluate_crossed_participant_item(
            primary_dataset,
            primary_spec,
            target=target,
            seed=20260928 + target_index * 100,
        )
        all_fold_rows.extend(crossed.fold_rows)
        all_prediction_rows.extend(crossed.prediction_rows)
        permutation = item_pair_permutation_test(
            primary_dataset,
            primary_spec,
            target=target,
            observed=models[PRIMARY_MODEL]["macro_participant_balanced_accuracy"],
            permutations=permutations,
            seed=20261028 + target_index,
        )
        pseudotrials = {}
        for pseudo_index, model_name in enumerate((PRIMARY_MODEL, "roi_mean_batch_centered")):
            pseudo_spec = next(spec for spec in FEATURE_SPECS if spec.name == model_name)
            pseudotrials[model_name] = pseudotrial_benchmark(
                datasets[model_name],
                pseudo_spec,
                target=target,
                repeats=pseudotrial_repeats,
                seed=20261128 + target_index * 10 + pseudo_index,
            )
        targets[target] = {
            "models": models,
            "crossed_participant_item": crossed.summary,
            "item_pair_permutation": permutation,
            "pseudotrials": pseudotrials,
        }

    report = {
        "schema": "brainviz.classifier_v2.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "analysis_status": "posthoc_exploratory_after_v1",
        "data_classification": data_kind,
        "analysis_config": str(config.path),
        "model_ready_epochs": str(model_ready),
        "participants": participants,
        "n_participants": len(participants),
        "primary_model": PRIMARY_MODEL,
        "targets": targets,
        "inference_policy": {
            "primary_unit": "participant",
            "primary_metric": "macro participant balanced accuracy",
            "population_test": "exact sign-flip of participant BA minus 0.5",
            "cohort_stimulus_test": "factorial-pair permutation shared across participants",
            "hyperparameter_selection": (
                "inner leave-one-participant-out; fixed C for primary model"
            ),
            "item_stress_test": "exclude held participant and held item fold",
            "batch_calibration": "label-free participant feature centering/z-scoring",
        },
        "limitations": [
            "V2 feature/model choices were made after inspecting V1 observed results.",
            "n=6 limits population-level classifier inference.",
            "All participants saw the same fixed stimulus order.",
            (
                "Batch-centered models cannot classify a first isolated trial without "
                "calibration data."
            ),
            (
                "Pseudo-trial repeats reuse source trials across repeats and are not "
                "independent samples."
            ),
        ],
    }
    fold_path = destination / "classifier_v2_fold_metrics.tsv"
    prediction_path = destination / "classifier_v2_predictions.tsv"
    _write_tsv(fold_path, all_fold_rows)
    _write_tsv(prediction_path, all_prediction_rows)
    figures = _plot_benchmark(report, destination)
    markdown_path = destination / "classifier_v2_summary.md"
    markdown_path.write_text(_build_markdown(report), encoding="utf-8")
    report["outputs"] = {
        "metrics": str(metrics_path),
        "fold_metrics": str(fold_path),
        "predictions": str(prediction_path),
        "summary": str(markdown_path),
        "figures": figures,
    }
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run leakage-aware post-hoc classifier V2 benchmarks"
    )
    parser.add_argument("--config", type=Path, default=Path("config/analysis.observed.toml"))
    parser.add_argument("--model-ready-tsv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--data-kind",
        choices=("observed", "synthetic_mock"),
        required=True,
    )
    parser.add_argument("--permutations", type=int, default=1_000)
    parser.add_argument("--pseudotrial-repeats", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_classifier_v2(
            config=load_analysis_config(args.config),
            model_ready_path=args.model_ready_tsv,
            output_root=args.output_root,
            data_kind=args.data_kind,
            permutations=args.permutations,
            pseudotrial_repeats=args.pseudotrial_repeats,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(report["outputs"]["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
