from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis_config import AnalysisConfig, MeasurementWindow, load_analysis_config
from .result_statistics import (
    bootstrap_curve_interval,
    condition_contrast,
    paired_effect_statistics,
    permutation_pvalue,
    split_half_reliability,
    stratified_trial_bootstrap,
)

CONDITIONS = ("SET_A", "SET_B", "SET_C", "SET_D")
CONDITION_COLORS = {
    "SET_A": "#D1495B",
    "SET_B": "#7A5195",
    "SET_C": "#168AAD",
    "SET_D": "#D9A21B",
}
CONDITION_LABELS = {
    "SET_A": "A  low fit / normal",
    "SET_B": "B  low fit / violation",
    "SET_C": "C  high fit / violation",
    "SET_D": "D  high fit / normal",
}
TEXT = "#18232B"
MUTED = "#65727C"
GRID = "#D6DDE1"
BACKGROUND = "#F7F8F6"
SEMANTIC_COLORS = ("#D1495B", "#168AAD")
GRAMMAR_COLORS = ("#7A5195", "#2A9D62")


@dataclass
class ParticipantBundle:
    participant: str
    qc_path: Path
    qc: dict[str, Any]
    features: pd.DataFrame
    epochs: dict[str, Any]
    raw_path: Path


def _is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.casefold().isin({"true", "1", "yes", "y"})


def _discover_bundles(
    config: AnalysisConfig,
    *,
    data_kind: str,
    model_ready_path: Path | None = None,
) -> list[ParticipantBundle]:
    import mne

    model_rows: pd.DataFrame | None = None
    if model_ready_path is not None:
        if not model_ready_path.is_file():
            raise FileNotFoundError(model_ready_path)
        model_rows = pd.read_csv(model_ready_path, sep="\t")
        required = {"participant", "anchor", "window", "trial_id", "model_eligible"}
        missing = required - set(model_rows.columns)
        if missing:
            raise ValueError(f"model-ready TSV columns are missing: {sorted(missing)}")
        model_rows["model_eligible"] = _is_true(model_rows["model_eligible"])

    qc_paths = sorted(
        config.study.derivatives_root.glob("sub-*/ses-*/eeg/*_preprocessing_qc.json")
    )
    if not qc_paths:
        raise FileNotFoundError(
            f"preprocessing QC files were not found: {config.study.derivatives_root}"
        )
    bundles: list[ParticipantBundle] = []
    for qc_path in qc_paths:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        participant = str(qc["participant"])
        run_id = str(qc["run_id"])
        source = Path(qc["source_xdf"]).resolve()
        source_parts = {part.casefold() for part in source.parts}
        if data_kind == "synthetic_mock" and "mock" not in source_parts:
            raise ValueError(f"synthetic report refuses non-mock input: {source}")
        if data_kind == "observed" and "mock" in source_parts:
            raise ValueError(f"observed report refuses mock input: {source}")
        feature_path = qc_path.parent / f"{run_id}_trial_features.tsv"
        raw_path = qc_path.parent / f"{run_id}_desc-filtered_raw.fif"
        if not feature_path.is_file() or not raw_path.is_file():
            raise FileNotFoundError(f"required participant derivatives are incomplete: {run_id}")
        features = pd.read_csv(feature_path, sep="\t")
        features["retained"] = _is_true(features["retained"])
        features["amplitude_uv"] = pd.to_numeric(features["amplitude_uv"], errors="coerce")
        participant_model_rows: pd.DataFrame | None = None
        if model_rows is not None:
            participant_model_rows = model_rows[
                model_rows["participant"].astype(str) == participant
            ]
            if participant_model_rows.empty:
                raise ValueError(f"model-ready TSV has no rows for {participant}")
            eligible_keys = {
                (str(row.anchor), str(row.window), str(row.trial_id))
                for row in participant_model_rows.itertuples()
                if bool(row.model_eligible)
            }
            feature_keys = list(
                zip(
                    features["anchor"].astype(str),
                    features["window"].astype(str),
                    features["trial_id"].astype(str),
                    strict=True,
                )
            )
            features["movement_qc_eligible"] = [key in eligible_keys for key in feature_keys]
            features["retained"] &= features["movement_qc_eligible"]
        epochs: dict[str, Any] = {}
        for anchor in {window.anchor for window in config.windows}:
            epoch_path = qc_path.parent / f"{run_id}_anchor-{anchor}_epo.fif"
            if not epoch_path.is_file():
                raise FileNotFoundError(epoch_path)
            anchor_epochs = mne.read_epochs(epoch_path, preload=True, verbose="ERROR")
            if participant_model_rows is not None:
                eligible_trial_ids = set(
                    participant_model_rows.loc[
                        (participant_model_rows["anchor"].astype(str) == anchor)
                        & participant_model_rows["model_eligible"],
                        "trial_id",
                    ].astype(str)
                )
                keep = anchor_epochs.metadata["trial_id"].astype(str).isin(
                    eligible_trial_ids
                ).to_numpy()
                anchor_epochs = anchor_epochs[keep]
            epochs[anchor] = anchor_epochs
        bundles.append(
            ParticipantBundle(
                participant=participant,
                qc_path=qc_path,
                qc=qc,
                features=features,
                epochs=epochs,
                raw_path=raw_path,
            )
        )
    participants = [bundle.participant for bundle in bundles]
    if len(participants) != len(set(participants)):
        raise ValueError(f"duplicate participant derivatives: {participants}")
    return bundles


def _condition_and_contrast_tables(
    bundles: list[ParticipantBundle],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    condition_rows: list[dict[str, Any]] = []
    for bundle in bundles:
        for window in config.windows:
            rows = bundle.features[bundle.features["window"] == window.name]
            for condition in CONDITIONS:
                cell = rows[rows["condition"] == condition]
                retained = cell[cell["retained"] & cell["amplitude_uv"].notna()]
                values = retained["amplitude_uv"].to_numpy(dtype=float)
                condition_rows.append(
                    {
                        "participant": bundle.participant,
                        "anchor": window.anchor,
                        "window": window.name,
                        "condition": condition,
                        "semantic_fit": "low" if condition in {"SET_A", "SET_B"} else "high",
                        "grammar": (
                            "violation" if condition in {"SET_B", "SET_C"} else "normal"
                        ),
                        "retained_trials": len(values),
                        "total_trials": len(cell),
                        "retained_fraction": len(values) / len(cell),
                        "mean_amplitude_uv": float(values.mean()),
                        "sd_amplitude_uv": float(values.std(ddof=1)),
                        "se_amplitude_uv": float(values.std(ddof=1) / math.sqrt(len(values))),
                    }
                )
    condition_table = pd.DataFrame(condition_rows)
    contrast_rows: list[dict[str, Any]] = []
    for (participant, anchor, window), rows in condition_table.groupby(
        ["participant", "anchor", "window"], sort=True
    ):
        values = dict(zip(rows["condition"], rows["mean_amplitude_uv"], strict=True))
        contrast_rows.append(
            {
                "participant": participant,
                "anchor": anchor,
                "window": window,
                "semantic_low_minus_high_uv": condition_contrast(
                    values, contrast="semantic"
                ),
                "grammar_violation_minus_normal_uv": condition_contrast(
                    values, contrast="grammar"
                ),
                "semantic_x_grammar_uv": condition_contrast(
                    values, contrast="interaction"
                ),
            }
        )
    return condition_table, pd.DataFrame(contrast_rows)


def _factor_curve(
    condition_curves: dict[str, np.ndarray],
    *,
    contrast: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if contrast == "semantic":
        first = (condition_curves["SET_A"] + condition_curves["SET_B"]) / 2.0
        second = (condition_curves["SET_C"] + condition_curves["SET_D"]) / 2.0
    elif contrast == "grammar":
        first = (condition_curves["SET_B"] + condition_curves["SET_C"]) / 2.0
        second = (condition_curves["SET_A"] + condition_curves["SET_D"]) / 2.0
    else:
        raise ValueError(f"unsupported waveform contrast: {contrast}")
    return first, second, first - second


def _roi_waveforms(
    bundles: list[ParticipantBundle],
    window: MeasurementWindow,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    curves: dict[str, list[np.ndarray]] = {condition: [] for condition in CONDITIONS}
    times: np.ndarray | None = None
    for bundle in bundles:
        epochs = bundle.epochs[window.anchor]
        channels = [channel for channel in window.channels if channel not in epochs.info["bads"]]
        picks = [epochs.ch_names.index(channel) for channel in channels]
        if times is None:
            times = epochs.times.copy()
        elif not np.allclose(times, epochs.times):
            raise ValueError("participant epoch time axes differ")
        for condition in CONDITIONS:
            data = epochs[condition].get_data(copy=False)[:, picks, :] * 1e6
            curves[condition].append(data.mean(axis=(0, 1)))
    if times is None:
        raise ValueError("no epochs available")
    return times, {condition: np.stack(values) for condition, values in curves.items()}


def _effect_topography(
    bundles: list[ParticipantBundle],
    window: MeasurementWindow,
    *,
    contrast: str,
) -> tuple[np.ndarray, Any]:
    participant_effects: list[np.ndarray] = []
    info = None
    for bundle in bundles:
        epochs = bundle.epochs[window.anchor]
        info = epochs.info
        mask = (epochs.times >= window.tmin_sec) & (epochs.times <= window.tmax_sec)
        condition_values: dict[str, np.ndarray] = {}
        for condition in CONDITIONS:
            data = epochs[condition].get_data(copy=False)[:, :, mask] * 1e6
            condition_values[condition] = data.mean(axis=(0, 2))
        if contrast == "semantic":
            effect = (condition_values["SET_A"] + condition_values["SET_B"]) / 2.0
            effect -= (condition_values["SET_C"] + condition_values["SET_D"]) / 2.0
        elif contrast == "grammar":
            effect = (condition_values["SET_B"] + condition_values["SET_C"]) / 2.0
            effect -= (condition_values["SET_A"] + condition_values["SET_D"]) / 2.0
        else:
            raise ValueError(contrast)
        participant_effects.append(effect)
    return np.stack(participant_effects), info


def _primary_metrics(
    contrast_table: pd.DataFrame,
    waveform_cache: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    config: AnalysisConfig,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    specifications = {
        "n400": ("semantic_low_minus_high_uv", "semantic", "negative"),
        "p600": ("grammar_violation_minus_normal_uv", "grammar", "positive"),
    }
    for index, window in enumerate(config.windows):
        field, waveform_contrast, expected_direction = specifications[window.name]
        values = contrast_table[contrast_table["window"] == window.name][field].to_numpy(
            dtype=float
        )
        statistics = paired_effect_statistics(
            values,
            expected_direction=expected_direction,
            seed=20260828 + index,
        )
        times, condition_curves = waveform_cache[window.name]
        _, _, difference = _factor_curve(condition_curves, contrast=waveform_contrast)
        grand_difference = difference.mean(axis=0)
        window_mask = (times >= window.tmin_sec) & (times <= window.tmax_sec)
        baseline_mask = (times >= config.epochs.baseline_tmin_sec) & (
            times <= config.epochs.baseline_tmax_sec
        )
        local = grand_difference[window_mask]
        local_times = times[window_mask]
        peak_index = int(np.argmin(local) if expected_direction == "negative" else np.argmax(local))
        baseline_rms = float(np.sqrt(np.mean(grand_difference[baseline_mask] ** 2)))
        peak = float(local[peak_index])
        output[window.name] = {
            "anchor": window.anchor,
            "window_sec": [window.tmin_sec, window.tmax_sec],
            "roi_channels": list(window.channels),
            "contrast": field,
            "expected_direction": expected_direction,
            "participant_statistics": statistics,
            "difference_wave_peak_uv": peak,
            "difference_wave_peak_latency_ms": float(local_times[peak_index] * 1000.0),
            "difference_wave_baseline_rms_uv": baseline_rms,
            "peak_to_baseline_rms_ratio": abs(peak) / baseline_rms if baseline_rms else math.inf,
        }
    return output


def _all_contrast_statistics(contrast_table: pd.DataFrame) -> dict[str, Any]:
    fields = {
        "semantic_low_minus_high_uv": "semantic_low_minus_high_uv",
        "grammar_violation_minus_normal_uv": "grammar_violation_minus_normal_uv",
        "semantic_x_grammar_uv": "semantic_x_grammar_uv",
    }
    output: dict[str, Any] = {}
    for window_index, window in enumerate(sorted(contrast_table["window"].unique())):
        rows = contrast_table[contrast_table["window"] == window]
        output[window] = {
            name: paired_effect_statistics(
                rows[field].to_numpy(dtype=float),
                seed=20261000 + window_index * 10 + field_index,
            )
            for field_index, (name, field) in enumerate(fields.items())
        }
    return output


def _reliability_metrics(
    bundles: list[ParticipantBundle],
    config: AnalysisConfig,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for index, window in enumerate(config.windows):
        cells: dict[tuple[str, str], np.ndarray] = {}
        for bundle in bundles:
            rows = bundle.features[
                (bundle.features["window"] == window.name)
                & bundle.features["retained"]
                & bundle.features["amplitude_uv"].notna()
            ]
            for condition in CONDITIONS:
                cells[(bundle.participant, condition)] = rows[
                    rows["condition"] == condition
                ]["amplitude_uv"].to_numpy(dtype=float)
        output[window.name] = split_half_reliability(
            cells,
            seed=20260828 + index,
        )
    return output


def _participant_forest_intervals(
    bundles: list[ParticipantBundle],
    *,
    window: str,
    contrast: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index, bundle in enumerate(bundles):
        data = bundle.features[
            (bundle.features["window"] == window)
            & bundle.features["retained"]
            & bundle.features["amplitude_uv"].notna()
        ]
        cells = {
            condition: data[data["condition"] == condition]["amplitude_uv"].to_numpy(
                dtype=float
            )
            for condition in CONDITIONS
        }
        cell_means = {condition: float(values.mean()) for condition, values in cells.items()}
        estimate = condition_contrast(cell_means, contrast=contrast)
        bootstrap = stratified_trial_bootstrap(
            cells,
            contrast=contrast,
            seed=20260828 + index,
        )
        rows.append(
            {
                "participant": bundle.participant,
                "window": window,
                "contrast": contrast,
                "estimate_uv": estimate,
                "bootstrap_low_uv": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_high_uv": float(np.quantile(bootstrap, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def _classifier_dataset(
    bundles: list[ParticipantBundle],
    window: MeasurementWindow,
    *,
    target: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    trial_ids: list[str] = []
    feature_names: list[str] = []
    bin_edges = np.linspace(window.tmin_sec, window.tmax_sec, 5)
    for bundle in bundles:
        epochs = bundle.epochs[window.anchor]
        data = epochs.get_data(copy=False) * 1e6
        binned: list[np.ndarray] = []
        if not feature_names:
            feature_names = [
                f"{channel}_{int(left * 1000)}-{int(right * 1000)}ms"
                for left, right in zip(bin_edges[:-1], bin_edges[1:], strict=True)
                for channel in epochs.ch_names
            ]
        for left, right in zip(bin_edges[:-1], bin_edges[1:], strict=True):
            mask = (epochs.times >= left) & (epochs.times <= right)
            binned.append(data[:, :, mask].mean(axis=2))
        features.append(np.concatenate(binned, axis=1))
        conditions = epochs.metadata["condition"].astype(str).to_numpy()
        if target == "semantic":
            labels.append(np.isin(conditions, ["SET_A", "SET_B"]).astype(int))
        elif target == "grammar":
            labels.append(np.isin(conditions, ["SET_B", "SET_C"]).astype(int))
        else:
            raise ValueError(target)
        groups.append(np.repeat(bundle.participant, len(epochs)))
        trial_ids.extend(epochs.metadata["trial_id"].astype(str).tolist())
    return (
        np.concatenate(features),
        np.concatenate(labels),
        np.concatenate(groups),
        trial_ids,
        feature_names,
    )


def _cross_validated_classifier(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    *,
    target: str,
    permutations: int = 250,
    seed: int = 20260828,
) -> dict[str, Any]:
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=2_000,
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )
    splitter = LeaveOneGroupOut()

    def predict(
        labels: np.ndarray,
        *,
        collect: bool,
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]:
        probabilities = np.zeros(len(labels), dtype=float)
        folds: list[dict[str, Any]] = []
        coefficients: list[np.ndarray] = []
        for train, test in splitter.split(X, labels, groups):
            fitted = clone(model).fit(X[train], labels[train])
            probability = fitted.predict_proba(X[test])[:, 1]
            probabilities[test] = probability
            if collect:
                predicted = (probability >= 0.5).astype(int)
                folds.append(
                    {
                        "target": target,
                        "held_out_participant": str(np.unique(groups[test])[0]),
                        "n_test_trials": len(test),
                        "balanced_accuracy": float(
                            balanced_accuracy_score(labels[test], predicted)
                        ),
                        "roc_auc": float(roc_auc_score(labels[test], probability)),
                        "macro_f1": float(f1_score(labels[test], predicted, average="macro")),
                    }
                )
                coefficients.append(
                    fitted.named_steps["classifier"].coef_.reshape(-1).copy()
                )
        return probabilities, folds, coefficients

    probabilities, folds, coefficients = predict(y, collect=True)
    predicted = (probabilities >= 0.5).astype(int)
    observed = float(balanced_accuracy_score(y, predicted))
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y, predicted, labels=[0, 1]
    ).ravel()
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations, dtype=float)
    for permutation in range(permutations):
        shuffled = y.copy()
        for participant in np.unique(groups):
            indices = np.flatnonzero(groups == participant)
            shuffled[indices] = rng.permutation(shuffled[indices])
        permuted_probability, _, _ = predict(shuffled, collect=False)
        null[permutation] = balanced_accuracy_score(
            shuffled, (permuted_probability >= 0.5).astype(int)
        )
    fpr, tpr, _ = roc_curve(y, probabilities)
    mean_coefficients = np.mean(np.abs(np.stack(coefficients)), axis=0)
    top_indices = np.argsort(mean_coefficients)[-10:][::-1]
    return {
        "target": target,
        "positive_class": "low semantic fit" if target == "semantic" else "grammar violation",
        "validation": "leave-one-participant-out",
        "n_participants": len(np.unique(groups)),
        "n_trials": len(y),
        "n_features": X.shape[1],
        "feature_definition": (
            "14 channels x four equal temporal bins within the prespecified window"
        ),
        "balanced_accuracy": observed,
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "matthews_correlation": float(matthews_corrcoef(y, predicted)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "sensitivity": float(true_positive / (true_positive + false_negative)),
        "specificity": float(true_negative / (true_negative + false_positive)),
        "confusion_matrix": {
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        },
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "permutation_count": permutations,
        "permutation_p_balanced_accuracy": permutation_pvalue(observed, null),
        "permutation_null_balanced_accuracy": null.tolist(),
        "folds": folds,
        "roc_curve": {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
        },
        "top_standardized_features": [
            {
                "feature": feature_names[index],
                "mean_absolute_coefficient": float(mean_coefficients[index]),
            }
            for index in top_indices
        ],
    }


def _classification_metrics(
    bundles: list[ParticipantBundle],
    config: AnalysisConfig,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    specifications = {"n400": "semantic", "p600": "grammar"}
    for index, window in enumerate(config.windows):
        target = specifications[window.name]
        X, y, groups, _, feature_names = _classifier_dataset(
            bundles,
            window,
            target=target,
        )
        output[target] = _cross_validated_classifier(
            X,
            y,
            groups,
            feature_names,
            target=target,
            seed=20260828 + index,
        )
    return output


def _spectral_metrics(
    bundles: list[ParticipantBundle],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    import mne

    participant_psd: list[np.ndarray] = []
    noise_rows: list[dict[str, Any]] = []
    participant_metrics: dict[str, Any] = {}
    frequencies: np.ndarray | None = None
    for bundle in bundles:
        raw = mne.io.read_raw_fif(bundle.raw_path, preload=False, verbose="ERROR")
        spectrum = raw.compute_psd(
            method="welch",
            fmin=0.5,
            fmax=30.0,
            n_fft=2048,
            n_overlap=1024,
            picks="eeg",
            verbose="ERROR",
        )
        psd, current_frequencies = spectrum.get_data(return_freqs=True)
        psd_uv = psd * 1e12
        participant_psd.append(psd_uv.mean(axis=0))
        if frequencies is None:
            frequencies = current_frequencies
        target_epochs = bundle.epochs["target"]
        baseline = (target_epochs.times >= -0.2) & (target_epochs.times <= 0.0)
        baseline_data = target_epochs.get_data(copy=False)[:, :, baseline] * 1e6
        channel_rms = np.sqrt(np.mean(baseline_data**2, axis=(0, 2)))
        for channel, value in zip(target_epochs.ch_names, channel_rms, strict=True):
            noise_rows.append(
                {
                    "participant": bundle.participant,
                    "channel": channel,
                    "baseline_rms_uv": float(value),
                }
            )
        alpha = (current_frequencies >= 8.0) & (current_frequencies <= 12.0)
        broadband = (current_frequencies >= 1.0) & (current_frequencies <= 30.0)
        mean_psd = psd_uv.mean(axis=0)
        alpha_power = float(np.trapezoid(mean_psd[alpha], current_frequencies[alpha]))
        total_power = float(
            np.trapezoid(mean_psd[broadband], current_frequencies[broadband])
        )
        participant_metrics[bundle.participant] = {
            "alpha_peak_hz": float(current_frequencies[alpha][np.argmax(mean_psd[alpha])]),
            "alpha_power_fraction": alpha_power / total_power,
            "median_baseline_channel_rms_uv": float(np.median(channel_rms)),
        }
    if frequencies is None:
        raise ValueError("no PSD data")
    return (
        frequencies,
        np.stack(participant_psd),
        pd.DataFrame(noise_rows),
        participant_metrics,
    )


def _qc_table(
    bundles: list[ParticipantBundle],
    contrast_table: pd.DataFrame,
    spectral_participants: dict[str, Any],
    *,
    data_kind: str,
    movement_filtered: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        qc = bundle.qc
        participant_contrasts = contrast_table[
            contrast_table["participant"] == bundle.participant
        ].set_index("window")
        rows.append(
            {
                "participant": bundle.participant,
                "data_classification": data_kind,
                "sampling_rate_nominal_hz": qc["sampling_rate_nominal_hz"],
                "sampling_rate_observed_hz": qc["sampling_rate_observed_hz"],
                "duration_sec": qc["duration_sec"],
                "eeg_sample_count": qc["eeg_sample_count"],
                "marker_count": qc["source_marker_qc"]["marker_count"],
                "alignment_median_ms": qc["source_alignment"][
                    "nearest_eeg_sample_offset_median_ms"
                ],
                "alignment_max_ms": qc["source_alignment"][
                    "nearest_eeg_sample_offset_max_ms"
                ],
                "target_retained": len(bundle.epochs["target"]),
                "target_retained_fraction": len(bundle.epochs["target"]) / 120,
                "predicate_retained": len(bundle.epochs["predicate"]),
                "predicate_retained_fraction": len(bundle.epochs["predicate"]) / 120,
                "epoch_inclusion": (
                    "automatic_qc_and_video_movement"
                    if movement_filtered
                    else "automatic_qc_only"
                ),
                "n400_semantic_effect_uv": participant_contrasts.loc[
                    "n400", "semantic_low_minus_high_uv"
                ],
                "p600_grammar_effect_uv": participant_contrasts.loc[
                    "p600", "grammar_violation_minus_normal_uv"
                ],
                **spectral_participants[bundle.participant],
            }
        )
    return pd.DataFrame(rows)


def _configure_plotting() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": "#AAB4BA",
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.facecolor": "white",
            "figure.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "svg.fonttype": "none",
        }
    )


def _slide_figure(
    title: str,
    subtitle: str,
    *,
    participants: list[str],
    data_kind: str,
) -> Any:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    figure = plt.figure(figsize=(13.333, 7.5), facecolor=BACKGROUND)
    is_mock = data_kind == "synthetic_mock"
    banner_color = "#8F201A" if is_mock else "#254E70"
    figure.add_artist(
        Rectangle((0, 0.955), 1, 0.045, transform=figure.transFigure, color=banner_color)
    )
    banner = (
        "SYNTHETIC MOCK DATA  |  PIPELINE VALIDATION ONLY  |  NOT A STUDY RESULT"
        if is_mock
        else "OBSERVED EEG DATA"
    )
    figure.text(0.5, 0.977, banner, ha="center", va="center", color="white", weight="bold")
    figure.text(0.055, 0.905, title, fontsize=22, weight="bold", color=TEXT, va="center")
    figure.text(0.055, 0.863, subtitle, fontsize=10.5, color=MUTED, va="center")
    figure.text(
        0.945,
        0.905,
        f"n={len(participants)}  |  {', '.join(participants)}",
        fontsize=10,
        color=MUTED,
        ha="right",
        va="center",
    )
    return figure


def _save_slide(figure: Any, path: Path) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240)
    svg_path = path.with_suffix(".svg")
    figure.savefig(svg_path)
    import matplotlib.pyplot as plt

    plt.close(figure)
    return [str(path), str(svg_path)]


def _plot_pipeline_qc(
    qc_table: pd.DataFrame,
    *,
    output_path: Path,
    data_kind: str,
) -> list[str]:
    from matplotlib.patches import FancyArrowPatch, Rectangle

    participants = qc_table["participant"].tolist()
    is_mock = data_kind == "synthetic_mock"
    movement_filtered = bool(
        (qc_table["epoch_inclusion"] == "automatic_qc_and_video_movement").all()
    )
    figure = _slide_figure(
        "Pipeline provenance and quality control",
        (
            "Recorded event timing is preserved; EEG values are deterministic synthetic fixtures."
            if is_mock
            else "Observed EEG and event timing are preserved through a provenance-locked pipeline."
        ),
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        2,
        3,
        left=0.055,
        right=0.955,
        bottom=0.075,
        top=0.80,
        height_ratios=(0.72, 1.35),
        hspace=0.34,
        wspace=0.32,
    )
    flow = figure.add_subplot(grid[0, :])
    flow.set_axis_off()
    labels = [
        "Recorded\nevents TSV",
        (
            "Synthetic 19-channel\nEPOC X stream"
            if is_mock
            else "Observed 19-channel\nEPOC X stream"
        ),
        "XDF + shared\ntimestamps",
        "Frozen MNE\npreprocessing",
        "Metrics +\nslide assets",
    ]
    colors = ["#D9A21B", "#168AAD", "#7A5195", "#2A9D62", "#D1495B"]
    centers = np.linspace(0.08, 0.92, len(labels))
    for index, (center, label, color) in enumerate(zip(centers, labels, colors, strict=True)):
        flow.add_patch(
            Rectangle(
                (center - 0.075, 0.23),
                0.15,
                0.54,
                transform=flow.transAxes,
                facecolor="white",
                edgecolor=color,
                linewidth=2.2,
            )
        )
        flow.text(center, 0.50, label, transform=flow.transAxes, ha="center", va="center")
        if index < len(labels) - 1:
            flow.add_patch(
                FancyArrowPatch(
                    (center + 0.08, 0.50),
                    (centers[index + 1] - 0.08, 0.50),
                    transform=flow.transAxes,
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=MUTED,
                    linewidth=1.3,
                )
            )

    retention = figure.add_subplot(grid[1, 0])
    x = np.arange(len(participants))
    width = 0.34
    retention.bar(
        x - width / 2,
        qc_table["target_retained_fraction"] * 100,
        width,
        label="Target / N400",
        color="#168AAD",
    )
    retention.bar(
        x + width / 2,
        qc_table["predicate_retained_fraction"] * 100,
        width,
        label="Predicate / P600",
        color="#D1495B",
    )
    retention.set_xticks(x, participants)
    retention.set_ylim(0, 105)
    retention.set_ylabel("Retained epochs (%)")
    retention.set_title(
        (
            "Artifact + movement-QC retention"
            if movement_filtered
            else "Automatic artifact retention"
        ),
        loc="left",
        weight="bold",
    )
    retention.grid(axis="y")
    retention.legend(frameon=False, fontsize=8, loc="lower left")

    alignment = figure.add_subplot(grid[1, 1])
    alignment.scatter(
        qc_table["alignment_median_ms"],
        qc_table["alignment_max_ms"],
        s=90,
        color=[
            CONDITION_COLORS[CONDITIONS[index % len(CONDITIONS)]]
            for index in range(len(participants))
        ],
        edgecolor="white",
        linewidth=1,
    )
    for _, row in qc_table.iterrows():
        alignment.annotate(
            row["participant"],
            (row["alignment_median_ms"], row["alignment_max_ms"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )
    alignment.axhline(1000 / 128 / 2, color="#8F201A", linestyle="--", linewidth=1)
    alignment.set_xlabel("Median marker-to-sample offset (ms)")
    alignment.set_ylabel("Maximum offset (ms)")
    alignment.set_title("XDF stream alignment", loc="left", weight="bold")
    alignment.grid()

    provenance = figure.add_subplot(grid[1, 2])
    provenance.set_axis_off()
    cards = [
        ("Sampling", f"{qc_table['sampling_rate_nominal_hz'].mean():.0f} Hz", "no upsampling"),
        (
            "Duration",
            f"{qc_table['duration_sec'].mean() / 60:.1f} min",
            "mean per fixture" if is_mock else "mean per participant",
        ),
        ("Markers", f"{int(qc_table['marker_count'].sum()):,}", "JSON events retained"),
        (
            "EEG origin",
            "100% synthetic" if is_mock else "observed EPOC X",
            "no human EEG imputed" if is_mock else "recovered framing tracked",
        ),
    ]
    for index, (label, value, note) in enumerate(cards):
        y = 0.86 - index * 0.23
        provenance.add_patch(
            Rectangle((0.02, y - 0.14), 0.96, 0.18, facecolor="white", edgecolor=GRID)
        )
        provenance.text(0.06, y, label.upper(), color=MUTED, fontsize=8, weight="bold")
        provenance.text(0.38, y, value, color=TEXT, fontsize=13, weight="bold")
        provenance.text(0.38, y - 0.065, note, color=MUTED, fontsize=7.5)
    provenance.set_title("Provenance lock", loc="left", weight="bold")
    return _save_slide(figure, output_path)


def _plot_erp(
    window: MeasurementWindow,
    times: np.ndarray,
    condition_curves: dict[str, np.ndarray],
    primary: dict[str, Any],
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:
    from matplotlib.patches import Rectangle

    contrast = "semantic" if window.name == "n400" else "grammar"
    first, second, difference = _factor_curve(condition_curves, contrast=contrast)
    factor_labels = (
        ("Low semantic fit", "High semantic fit")
        if contrast == "semantic"
        else ("Grammar violation", "Grammar normal")
    )
    factor_colors = SEMANTIC_COLORS if contrast == "semantic" else GRAMMAR_COLORS
    title = (
        "N400 response at target-word onset"
        if window.name == "n400"
        else "P600 response at predicate onset"
    )
    subtitle = (
        "Primary contrast: low minus high semantic fit in the prespecified 300-500 ms ROI."
        if window.name == "n400"
        else "Primary contrast: grammar violation minus normal in the prespecified 500-800 ms ROI."
    )
    figure = _slide_figure(
        title,
        subtitle,
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        1,
        3,
        left=0.06,
        right=0.96,
        bottom=0.11,
        top=0.78,
        width_ratios=(1.15, 1.15, 0.8),
        wspace=0.34,
    )
    condition_axis = figure.add_subplot(grid[0, 0])
    factor_axis = figure.add_subplot(grid[0, 1])
    metric_axis = figure.add_subplot(grid[0, 2])
    time_ms = times * 1000.0

    for condition in CONDITIONS:
        values = condition_curves[condition]
        low, high = bootstrap_curve_interval(values, seed=20260828 + CONDITIONS.index(condition))
        condition_axis.fill_between(
            time_ms,
            low,
            high,
            color=CONDITION_COLORS[condition],
            alpha=0.11,
            linewidth=0,
        )
        condition_axis.plot(
            time_ms,
            values.mean(axis=0),
            color=CONDITION_COLORS[condition],
            linewidth=1.8,
            label=CONDITION_LABELS[condition],
        )
    for axis in (condition_axis, factor_axis):
        axis.axvline(0, color=TEXT, linewidth=0.9)
        axis.axhline(0, color=MUTED, linewidth=0.7)
        axis.axvspan(
            window.tmin_sec * 1000,
            window.tmax_sec * 1000,
            color="#D6DDE1",
            alpha=0.42,
        )
        axis.invert_yaxis()
        axis.set_xlim(times[0] * 1000, times[-1] * 1000)
        axis.set_xlabel("Time from onset (ms)")
        axis.grid(axis="y")
    condition_axis.set_title("Four factorial conditions", loc="left", weight="bold")
    condition_axis.set_ylabel("Amplitude (uV, negative up)")
    condition_axis.legend(frameon=False, fontsize=7.5, loc="lower right")

    for index, (label, values, color) in enumerate(
        zip(factor_labels, (first, second), factor_colors, strict=True)
    ):
        low, high = bootstrap_curve_interval(values, seed=20260900 + index)
        factor_axis.fill_between(time_ms, low, high, color=color, alpha=0.15, linewidth=0)
        factor_axis.plot(time_ms, values.mean(axis=0), color=color, linewidth=2.2, label=label)
    factor_axis.set_title("Primary factor average", loc="left", weight="bold")
    factor_axis.legend(frameon=False, fontsize=8, loc="lower right")

    metric_axis.set_axis_off()
    stats = primary["participant_statistics"]
    cards = [
        (
            "Mean window effect",
            f"{stats['mean_uv']:+.2f} uV",
            f"participant t 95% interval  {stats['t_interval_95_uv'][0]:+.2f} to "
            f"{stats['t_interval_95_uv'][1]:+.2f}",
        ),
        (
            "Hedges g_z effect size",
            f"{stats['hedges_gz']:+.2f}",
            f"direction agreement  {stats['direction_count']}/{stats['n_participants']}",
        ),
        (
            "Difference-wave peak",
            f"{primary['difference_wave_peak_uv']:+.2f} uV",
            f"latency  {primary['difference_wave_peak_latency_ms']:.0f} ms",
        ),
        (
            "Peak / baseline RMS",
            f"{primary['peak_to_baseline_rms_ratio']:.1f}",
            f"exact sign-flip p  {stats['exact_sign_flip_p_two_sided']:.3f}",
        ),
    ]
    for index, (label, value, note) in enumerate(cards):
        y = 0.88 - index * 0.225
        metric_axis.add_patch(
            Rectangle((0.0, y - 0.15), 1.0, 0.19, facecolor="white", edgecolor=GRID)
        )
        metric_axis.text(0.06, y, label.upper(), color=MUTED, fontsize=8, weight="bold")
        metric_axis.text(0.06, y - 0.07, value, color=TEXT, fontsize=18, weight="bold")
        metric_axis.text(0.06, y - 0.125, note, color=MUTED, fontsize=7.6)
    metric_axis.text(
        0,
        -0.02,
        (
            "Uncertainty is participant-level. Synthetic fixtures are validation-only."
            if data_kind == "synthetic_mock"
            else (
                "Uncertainty is participant-level. With n=6, interpret all inference "
                "as exploratory."
            )
        ),
        color="#8F201A" if data_kind == "synthetic_mock" else MUTED,
        fontsize=8,
        wrap=True,
    )
    return _save_slide(figure, output_path)


def _plot_factorial(
    condition_table: pd.DataFrame,
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:

    figure = _slide_figure(
        "Factorial condition effects",
        "Participant-level means preserve the 2 x 2 semantic-fit by grammar design.",
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.955,
        bottom=0.09,
        top=0.79,
        hspace=0.42,
        wspace=0.28,
    )
    for row_index, window in enumerate(("n400", "p600")):
        rows = condition_table[condition_table["window"] == window]
        cell_axis = figure.add_subplot(grid[row_index, 0])
        interaction_axis = figure.add_subplot(grid[row_index, 1])
        for participant_index, participant in enumerate(participants):
            participant_rows = rows[rows["participant"] == participant].set_index("condition")
            values = [
                participant_rows.loc[condition, "mean_amplitude_uv"]
                for condition in CONDITIONS
            ]
            cell_axis.plot(
                np.arange(4),
                values,
                color="#AAB4BA",
                alpha=0.65,
                linewidth=0.9,
                marker="o",
                markersize=4,
            )
            for x, (condition, value) in enumerate(zip(CONDITIONS, values, strict=True)):
                cell_axis.scatter(
                    x + (participant_index - 1) * 0.045,
                    value,
                    color=CONDITION_COLORS[condition],
                    s=34,
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
        means = rows.groupby("condition")["mean_amplitude_uv"].mean()
        cell_axis.plot(
            np.arange(4),
            [means[condition] for condition in CONDITIONS],
            color=TEXT,
            linewidth=2.3,
            marker="D",
            markersize=6,
            label="group mean",
        )
        cell_axis.axhline(0, color=MUTED, linewidth=0.7)
        cell_axis.set_xticks(range(4), [condition.replace("SET_", "") for condition in CONDITIONS])
        cell_axis.set_ylabel("Mean amplitude (uV, negative up)")
        cell_axis.set_title(f"{window.upper()} condition cells", loc="left", weight="bold")
        cell_axis.invert_yaxis()
        cell_axis.grid(axis="y")

        for grammar, grammar_label, color, conditions in (
            ("normal", "Normal grammar", GRAMMAR_COLORS[1], ("SET_A", "SET_D")),
            ("violation", "Grammar violation", GRAMMAR_COLORS[0], ("SET_B", "SET_C")),
        ):
            del grammar
            participant_lines = []
            for participant in participants:
                lookup = rows[rows["participant"] == participant].set_index("condition")
                participant_lines.append(
                    [
                        lookup.loc[conditions[0], "mean_amplitude_uv"],
                        lookup.loc[conditions[1], "mean_amplitude_uv"],
                    ]
                )
            participant_lines_array = np.asarray(participant_lines)
            interaction_axis.plot(
                [0, 1],
                participant_lines_array.mean(axis=0),
                color=color,
                linewidth=2.5,
                marker="o",
                markersize=7,
                label=grammar_label,
            )
            for values in participant_lines_array:
                interaction_axis.plot([0, 1], values, color=color, alpha=0.20, linewidth=0.8)
        interaction_axis.set_xticks([0, 1], ["Low fit", "High fit"])
        interaction_axis.set_ylabel("Mean amplitude (uV, negative up)")
        interaction_axis.set_title(
            f"{window.upper()} semantic x grammar profile", loc="left", weight="bold"
        )
        interaction_axis.invert_yaxis()
        interaction_axis.grid(axis="y")
        interaction_axis.legend(frameon=False, fontsize=8)
    return _save_slide(figure, output_path)


def _plot_forest(
    n400_intervals: pd.DataFrame,
    p600_intervals: pd.DataFrame,
    primary: dict[str, Any],
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:

    figure = _slide_figure(
        "Participant effects and trial-bootstrap uncertainty",
        "Intervals resample trials within each factorial cell; pooled uncertainty "
        "resamples participants.",
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        1, 2, left=0.075, right=0.95, bottom=0.13, top=0.78, wspace=0.34
    )
    panels = [
        (
            n400_intervals,
            "N400 semantic: low - high",
            "n400",
            "#D1495B",
        ),
        (
            p600_intervals,
            "P600 grammar: violation - normal",
            "p600",
            "#7A5195",
        ),
    ]
    for axis, (table, title, metric, color) in zip(
        [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])],
        panels,
        strict=True,
    ):
        y = np.arange(len(table))[::-1] + 1
        values = table["estimate_uv"].to_numpy()
        low = table["bootstrap_low_uv"].to_numpy()
        high = table["bootstrap_high_uv"].to_numpy()
        axis.errorbar(
            values,
            y,
            xerr=np.vstack((values - low, high - values)),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=4,
            markersize=7,
        )
        stats = primary[metric]["participant_statistics"]
        pooled_y = 0
        pooled = stats["mean_uv"]
        pooled_low, pooled_high = stats["bootstrap_interval_95_uv"]
        axis.errorbar(
            pooled,
            pooled_y,
            xerr=np.asarray([[pooled - pooled_low], [pooled_high - pooled]]),
            fmt="D",
            color=TEXT,
            ecolor=TEXT,
            elinewidth=2.4,
            capsize=5,
            markersize=8,
        )
        axis.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        axis.set_yticks([*y, pooled_y], [*table["participant"].tolist(), "Pooled"])
        axis.set_xlabel("Effect (uV)")
        axis.set_title(title, loc="left", weight="bold")
        axis.grid(axis="x")
    return _save_slide(figure, output_path)


def _plot_topographies(
    n400_effects: np.ndarray,
    p600_effects: np.ndarray,
    info: Any,
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:
    import mne

    figure = _slide_figure(
        "Scalp distribution of primary effects",
        "Maps show participant-averaged, average-referenced channel effects in "
        "prespecified windows.",
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        1, 3, left=0.07, right=0.94, bottom=0.12, top=0.79, width_ratios=(1, 1, 0.75)
    )
    n400_axis = figure.add_subplot(grid[0, 0])
    p600_axis = figure.add_subplot(grid[0, 1])
    profile_axis = figure.add_subplot(grid[0, 2])
    maps = [
        (n400_effects.mean(axis=0), n400_axis, "N400: low - high fit", "300-500 ms"),
        (p600_effects.mean(axis=0), p600_axis, "P600: violation - normal", "500-800 ms"),
    ]
    images = []
    for data, axis, title, subtitle in maps:
        limit = max(1.0, float(np.max(np.abs(data))))
        image, _ = mne.viz.plot_topomap(
            data,
            info,
            axes=axis,
            show=False,
            cmap="RdBu_r",
            vlim=(-limit, limit),
            contours=6,
            sensors=True,
            names=info.ch_names,
            size=4,
        )
        images.append(image)
        axis.set_title(f"{title}\n{subtitle}", weight="bold", color=TEXT, pad=12)
        colorbar = figure.colorbar(image, ax=axis, shrink=0.72, pad=0.04)
        colorbar.set_label("Effect (uV)")

    profile_axis.axhline(0, color=MUTED, linewidth=0.8)
    x = np.arange(len(info.ch_names))
    width = 0.35
    profile_axis.bar(
        x - width / 2,
        n400_effects.mean(axis=0),
        width,
        color="#D1495B",
        label="N400 semantic",
    )
    profile_axis.bar(
        x + width / 2,
        p600_effects.mean(axis=0),
        width,
        color="#7A5195",
        label="P600 grammar",
    )
    profile_axis.set_xticks(x, info.ch_names, rotation=55, ha="right", fontsize=7)
    profile_axis.set_ylabel("Effect (uV)")
    profile_axis.set_title("Channel profile", loc="left", weight="bold")
    profile_axis.grid(axis="y")
    profile_axis.legend(frameon=False, fontsize=8)
    figure.text(
        0.945,
        0.055,
        "EPOC X lacks Cz/Pz; maps document the available 14-channel montage.",
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    return _save_slide(figure, output_path)


def _plot_spectral_quality(
    frequencies: np.ndarray,
    participant_psd: np.ndarray,
    noise_table: pd.DataFrame,
    reliability: dict[str, Any],
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:

    figure = _slide_figure(
        "Signal quality and measurement reliability",
        "Welch spectra, baseline channel noise, and repeated stratified split-half estimates.",
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        1, 3, left=0.06, right=0.955, bottom=0.12, top=0.78, wspace=0.36
    )
    psd_axis = figure.add_subplot(grid[0, 0])
    heat_axis = figure.add_subplot(grid[0, 1])
    reliability_axis = figure.add_subplot(grid[0, 2])
    colors = ["#D1495B", "#168AAD", "#D9A21B"]
    for index, participant in enumerate(participants):
        psd_axis.plot(
            frequencies,
            10 * np.log10(participant_psd[index]),
            color=colors[index % len(colors)],
            linewidth=1.5,
            alpha=0.8,
            label=participant,
        )
    psd_axis.plot(
        frequencies,
        10 * np.log10(participant_psd.mean(axis=0)),
        color=TEXT,
        linewidth=2.5,
        label="mean",
    )
    psd_axis.axvspan(8, 12, color="#D9A21B", alpha=0.15)
    psd_axis.set_xlabel("Frequency (Hz)")
    psd_axis.set_ylabel("PSD (dB uV^2/Hz)")
    psd_axis.set_title("Broadband spectrum", loc="left", weight="bold")
    psd_axis.grid()
    psd_axis.legend(frameon=False, fontsize=8)

    pivot = noise_table.pivot(index="participant", columns="channel", values="baseline_rms_uv")
    pivot = pivot.reindex(index=participants)
    image = heat_axis.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd")
    heat_axis.set_xticks(
        range(len(pivot.columns)),
        pivot.columns,
        rotation=55,
        ha="right",
        fontsize=7,
    )
    heat_axis.set_yticks(range(len(pivot.index)), pivot.index)
    heat_axis.set_title("Baseline RMS by channel", loc="left", weight="bold")
    colorbar = figure.colorbar(image, ax=heat_axis, shrink=0.68, pad=0.03)
    colorbar.set_label("uV RMS")

    reliability_axis.set_xlim(0, 1.05)
    reliability_axis.set_ylim(-0.7, 1.7)
    for y, window, color in ((1, "n400", "#D1495B"), (0, "p600", "#7A5195")):
        value = reliability[window]["median"]
        low, high = reliability[window]["interval_95"]
        reliability_axis.errorbar(
            value,
            y,
            xerr=np.asarray([[value - low], [high - value]]),
            fmt="o",
            color=color,
            ecolor=color,
            capsize=5,
            markersize=9,
            linewidth=2,
        )
        reliability_axis.text(value, y + 0.16, f"{value:.2f}", ha="center", weight="bold")
    reliability_axis.axvline(0.70, color=MUTED, linestyle="--", linewidth=1)
    reliability_axis.set_yticks([0, 1], ["P600", "N400"])
    reliability_axis.set_xlabel("Spearman-Brown reliability")
    reliability_axis.set_title("Split-half stability", loc="left", weight="bold")
    reliability_axis.grid(axis="x")
    reliability_axis.text(
        0,
        -0.30,
        "2,000 random within-cell splits. This checks pipeline measurement "
        "stability, not biological reliability.",
        transform=reliability_axis.transAxes,
        color=MUTED,
        fontsize=8,
        wrap=True,
    )
    return _save_slide(figure, output_path)


def _plot_classifier(
    classification: dict[str, Any],
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:

    figure = _slide_figure(
        "Leakage-controlled classification validation",
        "Logistic models use EEG window features only; every fold holds out one "
        "entire participant.",
        participants=participants,
        data_kind=data_kind,
    )
    grid = figure.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.955,
        bottom=0.09,
        top=0.78,
        hspace=0.40,
        wspace=0.30,
    )
    for row_index, (target, color) in enumerate(
        (("semantic", "#D1495B"), ("grammar", "#7A5195"))
    ):
        result = classification[target]
        roc_axis = figure.add_subplot(grid[row_index, 0])
        null_axis = figure.add_subplot(grid[row_index, 1])
        roc = result["roc_curve"]
        roc_axis.plot(
            roc["false_positive_rate"],
            roc["true_positive_rate"],
            color=color,
            linewidth=2.4,
            label=f"LOPO AUC = {result['roc_auc']:.2f}",
        )
        roc_axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=0.9)
        roc_axis.set_xlim(0, 1)
        roc_axis.set_ylim(0, 1.02)
        roc_axis.set_xlabel("False-positive rate")
        roc_axis.set_ylabel("True-positive rate")
        roc_axis.set_title(f"{target.title()} classifier ROC", loc="left", weight="bold")
        roc_axis.legend(frameon=False, fontsize=8, loc="lower right")
        roc_axis.grid()

        null = np.asarray(result["permutation_null_balanced_accuracy"])
        null_axis.hist(null, bins=18, color="#B8C1C7", edgecolor="white")
        null_axis.axvline(0.5, color=MUTED, linestyle="--", linewidth=1, label="chance")
        null_axis.axvline(
            result["balanced_accuracy"],
            color=color,
            linewidth=2.5,
            label=f"observed = {result['balanced_accuracy']:.2f}",
        )
        null_axis.set_xlabel("Balanced accuracy")
        null_axis.set_ylabel("Label permutations")
        null_axis.set_title(
            f"Within-participant permutation null ({result['permutation_count']})",
            loc="left",
            weight="bold",
        )
        null_axis.legend(frameon=False, fontsize=8)
        null_axis.text(
            0.99,
            0.92,
            f"macro F1  {result['macro_f1']:.2f}\n"
            f"permutation p  {result['permutation_p_balanced_accuracy']:.3f}",
            transform=null_axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color=TEXT,
            bbox={"facecolor": "white", "edgecolor": GRID, "pad": 6},
        )
        null_axis.grid(axis="y")
    return _save_slide(figure, output_path)


def _plot_summary(
    primary: dict[str, Any],
    qc_table: pd.DataFrame,
    reliability: dict[str, Any],
    classification: dict[str, Any],
    *,
    output_path: Path,
    data_kind: str,
    participants: list[str],
) -> list[str]:
    from matplotlib.patches import Rectangle

    figure = _slide_figure(
        "Pipeline validation summary" if data_kind == "synthetic_mock" else "Observed EEG summary",
        (
            "All outputs below are expected synthetic recovery checks, not empirical evidence."
            if data_kind == "synthetic_mock"
            else "Participant-level ERP effects after automatic artifact and video-movement QC."
        ),
        participants=participants,
        data_kind=data_kind,
    )
    axis = figure.add_axes((0.055, 0.08, 0.89, 0.72))
    axis.set_axis_off()
    mean_retention = 100 * qc_table[
        ["target_retained_fraction", "predicate_retained_fraction"]
    ].to_numpy().mean()
    movement_filtered = bool(
        (qc_table["epoch_inclusion"] == "automatic_qc_and_video_movement").all()
    )
    cards = [
        (
            "N400 semantic effect",
            f"{primary['n400']['participant_statistics']['mean_uv']:+.2f} uV",
            "low - high fit",
            "#D1495B",
        ),
        (
            "P600 grammar effect",
            f"{primary['p600']['participant_statistics']['mean_uv']:+.2f} uV",
            "violation - normal",
            "#7A5195",
        ),
        (
            "Epoch retention",
            f"{mean_retention:.1f}%",
            (
                "artifact + video movement QC"
                if movement_filtered
                else "fixed 250 uV rejection"
            ),
            "#168AAD",
        ),
        (
            "Marker alignment",
            f"{qc_table['alignment_max_ms'].max():.2f} ms",
            "worst nearest sample",
            "#D9A21B",
        ),
        (
            "N400 reliability",
            f"{reliability['n400']['median']:.2f}",
            "split-half median",
            "#2A9D62",
        ),
        (
            "Semantic LOPO AUC",
            f"{classification['semantic']['roc_auc']:.2f}",
            "participant-held-out",
            "#D1495B",
        ),
    ]
    for index, (label, value, note, color) in enumerate(cards):
        column = index % 3
        row = index // 3
        x = column * 0.33
        y = 0.72 - row * 0.34
        axis.add_patch(
            Rectangle((x, y), 0.30, 0.27, facecolor="white", edgecolor=GRID, linewidth=1.2)
        )
        axis.add_patch(Rectangle((x, y), 0.012, 0.27, facecolor=color, edgecolor=color))
        axis.text(x + 0.035, y + 0.205, label.upper(), fontsize=8.5, color=MUTED, weight="bold")
        axis.text(x + 0.035, y + 0.105, value, fontsize=24, color=TEXT, weight="bold")
        axis.text(x + 0.035, y + 0.042, note, fontsize=8.5, color=MUTED)
    boundary_face = "#FFF4F1" if data_kind == "synthetic_mock" else "#EDF4F7"
    boundary_edge = "#E9B7AE" if data_kind == "synthetic_mock" else "#A9C5D3"
    axis.add_patch(
        Rectangle(
            (0, -0.02),
            0.96,
            0.15,
            facecolor=boundary_face,
            edgecolor=boundary_edge,
        )
    )
    axis.text(
        0.025,
        0.065,
        "Interpretation boundary",
        color="#8F201A" if data_kind == "synthetic_mock" else "#254E70",
        fontsize=10,
        weight="bold",
        va="center",
    )
    axis.text(
        0.19,
        0.065,
        (
            "These fixtures prove that the software can recover known effects, reject "
            "injected artifacts, and produce analysis-ready outputs. They cannot replace "
            "observed EEG or be pooled with observed participants."
            if data_kind == "synthetic_mock"
            else "Observed n=6 results are exploratory. N400 is direction-consistent; "
            "P600 and participant-held-out classification remain uncertain."
        ),
        color=TEXT,
        fontsize=9,
        va="center",
        wrap=True,
    )
    return _save_slide(figure, output_path)


def _write_tables(
    output_root: Path,
    *,
    condition_table: pd.DataFrame,
    contrast_table: pd.DataFrame,
    qc_table: pd.DataFrame,
    forest_tables: tuple[pd.DataFrame, pd.DataFrame],
    noise_table: pd.DataFrame,
    classification: dict[str, Any],
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    tables = {
        "participant_condition_metrics.tsv": condition_table,
        "participant_contrasts.tsv": contrast_table,
        "participant_qc_metrics.tsv": qc_table,
        "participant_forest_intervals.tsv": pd.concat(forest_tables, ignore_index=True),
        "channel_baseline_noise.tsv": noise_table,
        "classifier_fold_metrics.tsv": pd.DataFrame(
            [
                fold
                for target in ("semantic", "grammar")
                for fold in classification[target]["folds"]
            ]
        ),
    }
    for filename, table in tables.items():
        path = output_root / filename
        table.to_csv(path, sep="\t", index=False)
        outputs[filename] = str(path)
    return outputs


def build_results_report(
    *,
    config: AnalysisConfig,
    output_root: str | Path,
    data_kind: str,
    overwrite: bool = False,
    model_ready_path: str | Path | None = None,
) -> dict[str, Any]:
    destination = Path(output_root).expanduser().resolve()
    if data_kind == "synthetic_mock" and "mock" not in {
        part.casefold() for part in destination.parts
    }:
        raise ValueError(
            f"synthetic report output must remain under a mock directory: {destination}"
        )
    report_path = destination / "metrics_summary.json"
    if report_path.exists() and not overwrite:
        raise FileExistsError(f"existing report will not be overwritten: {report_path}")
    destination.mkdir(parents=True, exist_ok=True)
    _configure_plotting()
    resolved_model_ready = (
        Path(model_ready_path).expanduser().resolve()
        if model_ready_path is not None
        else None
    )
    bundles = _discover_bundles(
        config,
        data_kind=data_kind,
        model_ready_path=resolved_model_ready,
    )
    participants = [bundle.participant for bundle in bundles]
    condition_table, contrast_table = _condition_and_contrast_tables(bundles, config)
    waveform_cache = {
        window.name: _roi_waveforms(bundles, window) for window in config.windows
    }
    primary = _primary_metrics(contrast_table, waveform_cache, config)
    all_contrasts = _all_contrast_statistics(contrast_table)
    reliability = _reliability_metrics(bundles, config)
    classification = _classification_metrics(bundles, config)
    frequencies, participant_psd, noise_table, spectral_participants = _spectral_metrics(
        bundles
    )
    qc_table = _qc_table(
        bundles,
        contrast_table,
        spectral_participants,
        data_kind=data_kind,
        movement_filtered=resolved_model_ready is not None,
    )
    n400_forest = _participant_forest_intervals(
        bundles, window="n400", contrast="semantic"
    )
    p600_forest = _participant_forest_intervals(
        bundles, window="p600", contrast="grammar"
    )
    windows = {window.name: window for window in config.windows}
    n400_topography, info = _effect_topography(
        bundles, windows["n400"], contrast="semantic"
    )
    p600_topography, _ = _effect_topography(
        bundles, windows["p600"], contrast="grammar"
    )

    figures: dict[str, list[str]] = {}
    figures["pipeline_qc"] = _plot_pipeline_qc(
        qc_table,
        output_path=destination / "01_pipeline_provenance_qc.png",
        data_kind=data_kind,
    )
    for number, window_name in ((2, "n400"), (3, "p600")):
        times, curves = waveform_cache[window_name]
        figures[f"erp_{window_name}"] = _plot_erp(
            windows[window_name],
            times,
            curves,
            primary[window_name],
            output_path=destination / f"{number:02d}_erp_{window_name}.png",
            data_kind=data_kind,
            participants=participants,
        )
    figures["factorial"] = _plot_factorial(
        condition_table,
        output_path=destination / "04_factorial_condition_effects.png",
        data_kind=data_kind,
        participants=participants,
    )
    figures["forest"] = _plot_forest(
        n400_forest,
        p600_forest,
        primary,
        output_path=destination / "05_participant_effect_forest.png",
        data_kind=data_kind,
        participants=participants,
    )
    figures["topographies"] = _plot_topographies(
        n400_topography,
        p600_topography,
        info,
        output_path=destination / "06_effect_topographies.png",
        data_kind=data_kind,
        participants=participants,
    )
    figures["spectral_quality"] = _plot_spectral_quality(
        frequencies,
        participant_psd,
        noise_table,
        reliability,
        output_path=destination / "07_spectral_quality_reliability.png",
        data_kind=data_kind,
        participants=participants,
    )
    figures["classification"] = _plot_classifier(
        classification,
        output_path=destination / "08_classifier_validation.png",
        data_kind=data_kind,
        participants=participants,
    )
    figures["summary"] = _plot_summary(
        primary,
        qc_table,
        reliability,
        classification,
        output_path=destination / "09_validation_summary.png",
        data_kind=data_kind,
        participants=participants,
    )
    tables = _write_tables(
        destination,
        condition_table=condition_table,
        contrast_table=contrast_table,
        qc_table=qc_table,
        forest_tables=(n400_forest, p600_forest),
        noise_table=noise_table,
        classification=classification,
    )
    slide_manifest = {
        "schema": "brainviz.slide_asset_manifest.v1",
        "data_classification": data_kind,
        "warning": "NOT A STUDY RESULT" if data_kind == "synthetic_mock" else None,
        "assets": [
            {
                "order": index + 1,
                "key": key,
                "png": paths[0],
                "svg": paths[1],
                "dimensions": "3200x1800 PNG; editable SVG",
            }
            for index, (key, paths) in enumerate(figures.items())
        ],
    }
    slide_manifest_path = destination / "slide_asset_manifest.json"
    slide_manifest_path.write_text(
        json.dumps(slide_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "schema": "brainviz.results_report.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "data_classification": data_kind,
        "warning": (
            "SYNTHETIC MOCK DATA: pipeline validation only; never pool with observed EEG."
            if data_kind == "synthetic_mock"
            else None
        ),
        "analysis_config": str(config.path),
        "model_ready_epochs": (
            str(resolved_model_ready) if resolved_model_ready is not None else None
        ),
        "epoch_inclusion": (
            "automatic artifact QC and video movement/rest exclusion"
            if resolved_model_ready is not None
            else "automatic artifact QC only"
        ),
        "participants": participants,
        "n_participants": len(participants),
        "primary_metrics": primary,
        "all_factorial_contrast_statistics": all_contrasts,
        "reliability": reliability,
        "classification": classification,
        "inference_policy": {
            "unit": "participant",
            "uncertainty": "participant bootstrap and t interval",
            "small_sample_test": "exact two-sided sign-flip",
            "classification_validation": "leave-one-participant-out",
            "classification_null": "labels permuted within participant",
            "interpretation": (
                "validation metrics only for synthetic_mock data"
                if data_kind == "synthetic_mock"
                else "exploratory observed-data inference; n=6"
            ),
        },
        "outputs": {
            "figures": figures,
            "tables": tables,
            "slide_manifest": str(slide_manifest_path),
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create advanced BrainViz ERP metrics and slide-ready figures"
    )
    parser.add_argument("--config", type=Path, default=Path("config/analysis.toml"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--data-kind",
        choices=("synthetic_mock", "observed"),
        required=True,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--model-ready-tsv",
        type=Path,
        help="all_epochs_with_qc.tsv; filters every ERP/classifier metric by model_eligible",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = build_results_report(
            config=load_analysis_config(args.config),
            output_root=args.output_root,
            data_kind=args.data_kind,
            overwrite=args.overwrite,
            model_ready_path=args.model_ready_tsv,
        )
    except (FileExistsError, FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"participants: {report['participants']}")
    print(report["outputs"]["slide_manifest"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
