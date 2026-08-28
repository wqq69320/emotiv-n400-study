from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

from .result_statistics import exact_sign_flip_pvalue, permutation_pvalue
from .surprisal import SurprisalConfig, load_surprisal_config, sha256_file

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCHEMA = "brainviz.surprisal_eeg_analysis.v1"
CONDITION_ORDER = ("SET_A", "SET_B", "SET_C", "SET_D")
CONDITION_LABELS = {
    "SET_A": "A: low fit / normal",
    "SET_B": "B: low fit / violation",
    "SET_C": "C: high fit / violation",
    "SET_D": "D: high fit / normal",
}
CONDITION_COLORS = {
    "SET_A": "#D1495B",
    "SET_B": "#7B4F9D",
    "SET_C": "#E3A21A",
    "SET_D": "#168AAD",
}
TEXT = "#17232B"
MUTED = "#65737E"
GRID = "#D7DEE2"
BASE = "#89959E"
EXTENDED = "#168AAD"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def zscore(values: pd.Series | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("z-score input contains non-finite values")
    scale = float(array.std(ddof=0))
    if scale <= 0:
        return np.zeros_like(array)
    return (array - float(array.mean())) / scale


def load_scored_stimuli(config: SurprisalConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest_path = config.scoring_output_root / "surprisal_manifest.json"
    score_path = config.scoring_output_root / "stimulus_surprisal.tsv"
    if not manifest_path.is_file() or not score_path.is_file():
        raise FileNotFoundError(
            "surprisal score가 없습니다. brainviz-surprisal-score를 먼저 실행하세요."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "brainviz.stimulus_surprisal.v1":
        raise ValueError("지원하지 않는 surprisal score schema입니다.")
    if manifest.get("model", {}).get("model_id") != config.model_id:
        raise ValueError("config와 score manifest의 model_id가 다릅니다.")
    if manifest.get("model", {}).get("revision") != config.revision:
        raise ValueError("config와 score manifest의 model revision이 다릅니다.")
    if sha256_file(score_path) != manifest["outputs"]["scores"]["sha256"]:
        raise ValueError("stimulus_surprisal.tsv checksum이 manifest와 다릅니다.")
    scores = pd.read_csv(score_path, sep="\t")
    required = {
        "trial_id",
        "item_id",
        "condition",
        "presentation_order",
        "target",
        "target_stem",
        "target_particle",
        "target_char_count",
        "context_char_count",
        "target_token_count",
        "surprisal_nats",
        "mean_token_surprisal_nats",
    }
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"surprisal score columns are missing: {sorted(missing)}")
    if len(scores) != config.expected_main_trials or scores["trial_id"].duplicated().any():
        raise ValueError("surprisal score는 중복 없는 120개 main trial이어야 합니다.")
    return scores, manifest


def build_eeg_surprisal_dataset(
    model_ready: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "participant",
        "trial_id",
        "item_id",
        "condition",
        "anchor",
        "window",
        "amplitude_uv",
        "semantic_fit_low",
        "grammar_violation",
        "model_eligible",
    }
    missing = required - set(model_ready.columns)
    if missing:
        raise ValueError(f"model-ready columns are missing: {sorted(missing)}")
    eligible = (
        (model_ready["anchor"].astype(str) == "target")
        & (model_ready["window"].astype(str) == "n400")
        & _as_bool(model_ready["model_eligible"])
    )
    eeg = model_ready.loc[eligible].copy()
    if eeg.empty:
        raise ValueError("model-eligible N400 EEG row가 없습니다.")
    if eeg.duplicated(["participant", "trial_id"]).any():
        raise ValueError("participant-trial N400 row가 중복되었습니다.")

    scored = scores.copy()
    scored["z_surprisal"] = zscore(scored["surprisal_nats"])
    scored["z_mean_token_surprisal"] = zscore(
        scored["mean_token_surprisal_nats"]
    )
    scored["z_target_char_count"] = zscore(scored["target_char_count"])
    scored["z_context_char_count"] = zscore(scored["context_char_count"])
    scored["z_target_token_count"] = zscore(scored["target_token_count"])
    scored["z_presentation_order"] = zscore(scored["presentation_order"])
    score_columns = [
        "trial_id",
        "item_id",
        "condition",
        "presentation_order",
        "target",
        "target_stem",
        "target_particle",
        "target_char_count",
        "context_char_count",
        "target_token_count",
        "surprisal_nats",
        "surprisal_bits",
        "mean_token_surprisal_nats",
        "z_surprisal",
        "z_mean_token_surprisal",
        "z_target_char_count",
        "z_context_char_count",
        "z_target_token_count",
        "z_presentation_order",
    ]
    joined = eeg.merge(
        scored[score_columns],
        on="trial_id",
        how="left",
        suffixes=("_eeg", ""),
        validate="many_to_one",
    )
    if joined["surprisal_nats"].isna().any():
        missing_ids = joined.loc[joined["surprisal_nats"].isna(), "trial_id"].unique()
        raise ValueError(f"surprisal score가 없는 EEG trial이 있습니다: {missing_ids.tolist()}")
    for name in ("item_id", "condition"):
        eeg_name = f"{name}_eeg"
        mismatch = joined[eeg_name].astype(str) != joined[name].astype(str)
        if mismatch.any():
            raise ValueError(f"EEG와 surprisal의 {name}가 다릅니다.")
        joined = joined.drop(columns=eeg_name)

    joined["semantic_fit_low"] = joined["semantic_fit_low"].astype(int)
    joined["grammar_violation"] = joined["grammar_violation"].astype(int)
    joined["semantic_x_grammar"] = (
        joined["semantic_fit_low"] * joined["grammar_violation"]
    )
    joined["particle_consonant_form"] = joined["target_particle"].isin({"을", "이"}).astype(int)
    joined["amplitude_uv"] = pd.to_numeric(joined["amplitude_uv"], errors="raise")
    return joined.sort_values(["participant", "presentation_order"]).reset_index(drop=True)


def build_regression_design(
    frame: pd.DataFrame,
    *,
    item_fixed_effects: bool,
    score_column: str = "z_surprisal",
) -> pd.DataFrame:
    design = frame[
        [
            score_column,
            "semantic_fit_low",
            "grammar_violation",
            "semantic_x_grammar",
            "z_target_char_count",
            "z_target_token_count",
            "z_presentation_order",
            "particle_consonant_form",
        ]
    ].astype(float).copy()
    design = design.rename(columns={score_column: "surprisal"})
    if design["surprisal"].nunique(dropna=False) <= 1:
        raise ValueError(f"surprisal score has no variance: {score_column}")
    constant_controls = [
        column
        for column in design.columns
        if column != "surprisal" and design[column].nunique(dropna=False) <= 1
    ]
    design = design.drop(columns=constant_controls)
    if item_fixed_effects:
        item_dummies = pd.get_dummies(
            frame["item_id"].astype(str), prefix="item", drop_first=True, dtype=float
        )
        design = pd.concat(
            [design.reset_index(drop=True), item_dummies.reset_index(drop=True)],
            axis=1,
        )
    design.insert(0, "intercept", 1.0)
    selected: list[str] = []
    current_rank = 0
    for column in design.columns:
        candidate = design[selected + [column]].to_numpy(dtype=float)
        candidate_rank = int(np.linalg.matrix_rank(candidate))
        if candidate_rank > current_rank:
            selected.append(column)
            current_rank = candidate_rank
    if "surprisal" not in selected:
        raise ValueError("surprisal is not identifiable in the participant regression")
    return design[selected]


def fit_participant_slopes(
    dataset: pd.DataFrame,
    *,
    item_fixed_effects: bool,
    score_column: str = "z_surprisal",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for participant, frame in dataset.groupby("participant", sort=True):
        frame = frame.reset_index(drop=True)
        design = build_regression_design(
            frame,
            item_fixed_effects=item_fixed_effects,
            score_column=score_column,
        )
        x = design.to_numpy(dtype=float)
        y = frame["amplitude_uv"].to_numpy(dtype=float)
        coefficients, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
        predictions = x @ coefficients
        residuals = y - predictions
        dof = len(y) - int(rank)
        residual_variance = float(np.sum(residuals**2) / dof) if dof > 0 else math.nan
        covariance = residual_variance * np.linalg.pinv(x.T @ x)
        index = design.columns.get_loc("surprisal")
        standard_error = (
            math.sqrt(max(float(covariance[index, index]), 0.0))
            if math.isfinite(residual_variance)
            else math.nan
        )
        coefficient = float(coefficients[index])
        rows.append(
            {
                "participant": str(participant),
                "n_trials": len(frame),
                "n_items": int(frame["item_id"].nunique()),
                "item_fixed_effects": item_fixed_effects,
                "score": score_column,
                "surprisal_slope_uv_per_sd": coefficient,
                "surprisal_slope_se": standard_error,
                "surprisal_slope_t": (
                    coefficient / standard_error if standard_error > 0 else math.nan
                ),
                "design_columns": x.shape[1],
                "design_rank": int(rank),
                "full_rank": bool(rank == x.shape[1]),
                "condition_number": (
                    float(singular[0] / singular[-1]) if singular[-1] > 0 else math.inf
                ),
                "residual_rmse_uv": float(np.sqrt(np.mean(residuals**2))),
            }
        )
    return pd.DataFrame(rows)


def participant_slope_statistics(slopes: pd.Series | np.ndarray) -> dict[str, Any]:
    values = np.asarray(slopes, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("participant slope가 두 개 이상 필요합니다.")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(values.size)
    critical = float(stats.t.ppf(0.975, df=values.size - 1))
    return {
        "n_participants": int(values.size),
        "mean_slope_uv_per_sd": mean,
        "sd_slope_uv_per_sd": sd,
        "t_interval_95_uv_per_sd": [mean - critical * se, mean + critical * se],
        "exact_sign_flip_p_two_sided": exact_sign_flip_pvalue(values),
        "negative_slope_count": int(np.sum(values < 0)),
        "positive_slope_count": int(np.sum(values > 0)),
        "minimum_slope": float(values.min()),
        "maximum_slope": float(values.max()),
    }


def assign_item_folds(item_ids: pd.Series, n_folds: int) -> dict[str, int]:
    items = sorted(item_ids.astype(str).unique().tolist())
    if len(items) < n_folds:
        raise ValueError("item 수보다 fold 수가 많습니다.")
    return {item: index % n_folds for index, item in enumerate(items)}


def build_cv_base_features(dataset: pd.DataFrame) -> pd.DataFrame:
    features = dataset[
        [
            "semantic_fit_low",
            "grammar_violation",
            "semantic_x_grammar",
            "z_target_char_count",
            "z_context_char_count",
            "z_target_token_count",
            "z_presentation_order",
            "particle_consonant_form",
        ]
    ].astype(float).copy()
    participant = pd.get_dummies(
        dataset["participant"].astype(str), prefix="participant", drop_first=True, dtype=float
    )
    result = pd.concat(
        [features.reset_index(drop=True), participant.reset_index(drop=True)], axis=1
    )
    constant = [column for column in result if result[column].nunique(dropna=False) <= 1]
    return result.drop(columns=constant)


def cross_validated_predictions(
    x: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    if x.shape[0] != y.size or y.size != folds.size:
        raise ValueError("CV arrays have incompatible shapes")
    predictions = np.full(y.shape, np.nan, dtype=float)
    for fold in sorted(np.unique(folds).tolist()):
        train = folds != fold
        test = folds == fold
        model = Ridge(alpha=alpha, fit_intercept=True)
        model.fit(x[train], y[train])
        predictions[test] = model.predict(x[test])
    if not np.isfinite(predictions).all():
        raise RuntimeError("cross-validation predictions are incomplete")
    return predictions


def regression_metrics(y: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    residual = np.asarray(y, dtype=float) - np.asarray(predictions, dtype=float)
    return {
        "rmse_uv": float(np.sqrt(np.mean(residual**2))),
        "mae_uv": float(mean_absolute_error(y, predictions)),
        "r2": float(r2_score(y, predictions)),
    }


def evaluate_incremental_item_cv(
    dataset: pd.DataFrame,
    *,
    item_folds: int,
    alpha: float,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    fold_map = assign_item_folds(dataset["item_id"], item_folds)
    folds = dataset["item_id"].astype(str).map(fold_map).to_numpy(dtype=int)
    base_frame = build_cv_base_features(dataset)
    x_base = base_frame.to_numpy(dtype=float)
    score = dataset["z_surprisal"].to_numpy(dtype=float)
    x_extended = np.column_stack([x_base, score])
    y = dataset["amplitude_uv"].to_numpy(dtype=float)
    pred_base = cross_validated_predictions(x_base, y, folds, alpha=alpha)
    pred_extended = cross_validated_predictions(x_extended, y, folds, alpha=alpha)
    base_metrics = regression_metrics(y, pred_base)
    extended_metrics = regression_metrics(y, pred_extended)

    prediction_table = dataset[
        ["participant", "trial_id", "item_id", "condition", "amplitude_uv", "z_surprisal"]
    ].copy()
    prediction_table["item_fold"] = folds
    prediction_table["prediction_base_uv"] = pred_base
    prediction_table["prediction_plus_surprisal_uv"] = pred_extended
    prediction_table["squared_error_base"] = (y - pred_base) ** 2
    prediction_table["squared_error_plus_surprisal"] = (y - pred_extended) ** 2

    participant_rows = []
    for participant, frame in prediction_table.groupby("participant", sort=True):
        observed = frame["amplitude_uv"].to_numpy(dtype=float)
        base = frame["prediction_base_uv"].to_numpy(dtype=float)
        extended = frame["prediction_plus_surprisal_uv"].to_numpy(dtype=float)
        base_rmse = float(np.sqrt(np.mean((observed - base) ** 2)))
        extended_rmse = float(np.sqrt(np.mean((observed - extended) ** 2)))
        participant_rows.append(
            {
                "participant": str(participant),
                "n_trials": len(frame),
                "base_rmse_uv": base_rmse,
                "plus_surprisal_rmse_uv": extended_rmse,
                "delta_rmse_uv": base_rmse - extended_rmse,
            }
        )
    participant_table = pd.DataFrame(participant_rows)
    report = {
        "validation": "five-fold held-out-item cross-validation",
        "fold_assignment": "sorted item_id modulo fold count",
        "n_folds": item_folds,
        "ridge_alpha": alpha,
        "base_features": base_frame.columns.tolist(),
        "extended_feature": "z_surprisal",
        "base": base_metrics,
        "plus_surprisal": extended_metrics,
        "delta_rmse_uv": base_metrics["rmse_uv"] - extended_metrics["rmse_uv"],
        "delta_mae_uv": base_metrics["mae_uv"] - extended_metrics["mae_uv"],
        "delta_r2": extended_metrics["r2"] - base_metrics["r2"],
        "participant_macro_delta_rmse_uv": float(participant_table["delta_rmse_uv"].mean()),
        "participants_improved": int((participant_table["delta_rmse_uv"] > 0).sum()),
        "n_participants": len(participant_table),
        "item_fold_map": fold_map,
    }
    return report, prediction_table, x_base, y, folds


def run_surprisal_permutation_test(
    dataset: pd.DataFrame,
    *,
    x_base: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    base_rmse: float,
    observed_delta_rmse: float,
    alpha: float,
    permutations: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    trial_table = dataset[
        ["trial_id", "condition", "z_surprisal"]
    ].drop_duplicates("trial_id").reset_index(drop=True)
    if len(trial_table) != dataset["trial_id"].nunique():
        raise ValueError("trial surprisal mapping is not unique")
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations, dtype=float)
    for permutation in range(permutations):
        permuted = trial_table.copy()
        for _, indices in permuted.groupby("condition", sort=True).groups.items():
            positions = np.asarray(list(indices), dtype=int)
            values = permuted.loc[positions, "z_surprisal"].to_numpy(dtype=float)
            permuted.loc[positions, "z_surprisal"] = rng.permutation(values)
        score_map = dict(zip(permuted["trial_id"], permuted["z_surprisal"], strict=True))
        score = dataset["trial_id"].map(score_map).to_numpy(dtype=float)
        x_extended = np.column_stack([x_base, score])
        predictions = cross_validated_predictions(x_extended, y, folds, alpha=alpha)
        rmse = regression_metrics(y, predictions)["rmse_uv"]
        null[permutation] = base_rmse - rmse
    p_value = permutation_pvalue(observed_delta_rmse, null)
    table = pd.DataFrame(
        {"permutation": np.arange(1, permutations + 1), "delta_rmse_uv": null}
    )
    report = {
        "method": (
            "surprisal shuffled across items within each condition; "
            "mapping shared by participants"
        ),
        "statistic": "base RMSE minus plus-surprisal RMSE; positive favors surprisal",
        "permutations": permutations,
        "seed": seed,
        "observed_delta_rmse_uv": observed_delta_rmse,
        "null_mean_delta_rmse_uv": float(null.mean()),
        "null_interval_95_uv": [float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))],
        "p_value_one_sided": p_value,
    }
    return report, table


def stimulus_level_table(dataset: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    eeg = (
        dataset.groupby("trial_id", as_index=False)
        .agg(
            mean_n400_uv=("amplitude_uv", "mean"),
            sd_n400_uv=("amplitude_uv", "std"),
            n_participants=("participant", "nunique"),
        )
    )
    columns = [
        "trial_id",
        "item_id",
        "condition",
        "presentation_order",
        "target",
        "target_stem",
        "target_particle",
        "target_char_count",
        "context_char_count",
        "target_token_count",
        "surprisal_nats",
        "mean_token_surprisal_nats",
    ]
    result = scores[columns].merge(eeg, on="trial_id", how="left", validate="one_to_one")
    result["semantic_fit_low"] = result["condition"].isin({"SET_A", "SET_B"}).astype(int)
    result["grammar_violation"] = result["condition"].isin({"SET_B", "SET_C"}).astype(int)
    return result.sort_values("presentation_order").reset_index(drop=True)


def item_surprisal_contrasts(stimuli: pd.DataFrame) -> pd.DataFrame:
    pivot = stimuli.pivot(index="item_id", columns="condition", values="surprisal_nats")
    missing = set(CONDITION_ORDER) - set(pivot.columns)
    if missing or pivot[list(CONDITION_ORDER)].isna().any().any():
        raise ValueError(f"item-level factorial cells are incomplete: {sorted(missing)}")
    result = pd.DataFrame(index=pivot.index)
    result["semantic_low_minus_high_nats"] = (
        pivot["SET_A"] + pivot["SET_B"] - pivot["SET_C"] - pivot["SET_D"]
    ) / 2.0
    result["grammar_violation_minus_normal_nats"] = (
        pivot["SET_B"] + pivot["SET_C"] - pivot["SET_A"] - pivot["SET_D"]
    ) / 2.0
    result["interaction_nats"] = (
        (pivot["SET_B"] - pivot["SET_A"])
        - (pivot["SET_C"] - pivot["SET_D"])
    )
    return result.reset_index()


def item_contrast_statistics(
    contrasts: pd.DataFrame,
    *,
    iterations: int = 100_000,
    seed: int = 20260828,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {}
    for column in (
        "semantic_low_minus_high_nats",
        "grammar_violation_minus_normal_nats",
        "interaction_nats",
    ):
        values = contrasts[column].to_numpy(dtype=float)
        mean = float(values.mean())
        standard_error = float(stats.sem(values))
        critical = float(stats.t.ppf(0.975, df=len(values) - 1))
        signs = rng.choice((-1.0, 1.0), size=(iterations, len(values)))
        null = np.abs((signs * values).mean(axis=1))
        monte_carlo_p = float((1 + np.sum(null >= abs(mean) - 1e-12)) / (iterations + 1))
        t_test = stats.ttest_1samp(values, popmean=0.0)
        report[column] = {
            "n_items": len(values),
            "mean_nats": mean,
            "sd_nats": float(values.std(ddof=1)),
            "t_interval_95_nats": [
                mean - critical * standard_error,
                mean + critical * standard_error,
            ],
            "one_sample_t": float(t_test.statistic),
            "one_sample_t_p_two_sided": float(t_test.pvalue),
            "monte_carlo_sign_flip_iterations": iterations,
            "monte_carlo_sign_flip_p_two_sided": monte_carlo_p,
            "positive_item_count": int(np.sum(values > 0)),
            "negative_item_count": int(np.sum(values < 0)),
        }
    return report


def predictor_correlations(stimuli: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = stimuli[
        [
            "surprisal_nats",
            "mean_token_surprisal_nats",
            "semantic_fit_low",
            "grammar_violation",
            "target_char_count",
            "target_token_count",
            "context_char_count",
            "presentation_order",
        ]
    ].astype(float)
    return values.corr(method="pearson"), values.corr(method="spearman")


def _configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save_pair(figure: Any, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    figure.savefig(outputs[0], dpi=300, bbox_inches="tight")
    figure.savefig(outputs[1], bbox_inches="tight")
    plt.close(figure)
    return outputs


def _title_with_subtitle(axis: Any, title: str, subtitle: str) -> None:
    axis.set_title(title, loc="left", weight="bold", y=1.095)
    axis.text(
        0,
        1.025,
        subtitle,
        transform=axis.transAxes,
        color=MUTED,
        va="bottom",
    )


def plot_surprisal_by_condition(stimuli: pd.DataFrame, stem: Path) -> list[Path]:
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    rng = np.random.default_rng(20260828)
    arrays = [
        stimuli.loc[stimuli["condition"] == condition, "surprisal_nats"].to_numpy()
        for condition in CONDITION_ORDER
    ]
    boxes = axis.boxplot(
        arrays,
        positions=np.arange(4),
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": TEXT, "linewidth": 1.5},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
    )
    for patch, condition in zip(boxes["boxes"], CONDITION_ORDER, strict=True):
        patch.set_facecolor(CONDITION_COLORS[condition])
        patch.set_alpha(0.22)
        patch.set_edgecolor(CONDITION_COLORS[condition])
    for index, (condition, values) in enumerate(zip(CONDITION_ORDER, arrays, strict=True)):
        jitter = rng.normal(0, 0.055, len(values))
        axis.scatter(
            index + jitter,
            values,
            s=21,
            alpha=0.75,
            color=CONDITION_COLORS[condition],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        axis.scatter(index, values.mean(), marker="D", s=50, color=TEXT, zorder=4)
    axis.set_xticks(
        np.arange(4),
        [
            "A\nlow / normal",
            "B\nlow / violation",
            "C\nhigh / violation",
            "D\nhigh / normal",
        ],
    )
    axis.set_ylabel("Target eojeol surprisal (nats)")
    _title_with_subtitle(
        axis,
        "Causal-LM surprisal across the four stimulus conditions",
        "Each point is one displayed target; diamonds are condition means (30 trials/cell).",
    )
    axis.grid(axis="x", visible=False)
    return _save_pair(figure, stem)


def plot_surprisal_vs_n400(stimuli: pd.DataFrame, stem: Path) -> list[Path]:
    observed = stimuli.dropna(subset=["mean_n400_uv"]).copy()
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for condition in CONDITION_ORDER:
        frame = observed[observed["condition"] == condition]
        axis.scatter(
            frame["surprisal_nats"],
            frame["mean_n400_uv"],
            s=42,
            color=CONDITION_COLORS[condition],
            marker="^" if condition in {"SET_B", "SET_C"} else "o",
            edgecolor="white",
            linewidth=0.55,
            alpha=0.88,
            label=CONDITION_LABELS[condition],
        )
    x = observed["surprisal_nats"].to_numpy(dtype=float)
    y = observed["mean_n400_uv"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, deg=1)
    line_x = np.linspace(x.min(), x.max(), 100)
    axis.plot(line_x, intercept + slope * line_x, color=TEXT, linewidth=1.5, label="raw trend")
    correlation = float(np.corrcoef(x, y)[0, 1])
    axis.set_xlabel("Target eojeol surprisal (nats)")
    axis.set_ylabel("Mean retained N400 amplitude (uV; negative upward)")
    axis.invert_yaxis()
    axis.set_title("Stimulus surprisal and observed N400 amplitude", loc="left", weight="bold")
    axis.text(
        0.01,
        0.98,
        f"raw stimulus-level r = {correlation:.3f}; inferential model controls condition and item",
        transform=axis.transAxes,
        va="top",
        color=MUTED,
    )
    axis.legend(frameon=False, fontsize=7.6, ncol=2, loc="lower right")
    return _save_pair(figure, stem)


def plot_participant_slopes(
    slopes: pd.DataFrame,
    statistics: dict[str, Any],
    stem: Path,
) -> list[Path]:
    ordered = slopes.sort_values("surprisal_slope_uv_per_sd").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(ordered))
    values = ordered["surprisal_slope_uv_per_sd"].to_numpy(dtype=float)
    errors = ordered["surprisal_slope_se"].to_numpy(dtype=float) * 1.96
    colors = ["#168AAD" if value < 0 else "#D1495B" for value in values]
    axis.errorbar(
        values,
        y,
        xerr=errors,
        fmt="none",
        ecolor=BASE,
        elinewidth=1.2,
        capsize=3,
        zorder=2,
    )
    axis.scatter(values, y, s=55, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    mean = statistics["mean_slope_uv_per_sd"]
    low, high = statistics["t_interval_95_uv_per_sd"]
    group_y = len(ordered) + 0.5
    axis.errorbar(
        mean,
        group_y,
        xerr=[[mean - low], [high - mean]],
        fmt="D",
        color=TEXT,
        ecolor=TEXT,
        capsize=4,
        markersize=7,
        label="participant mean + t 95% CI",
    )
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks(
        list(y) + [group_y],
        ordered["participant"].tolist() + ["Group"],
    )
    axis.set_xlabel("N400 change per 1 SD higher surprisal (uV)")
    _title_with_subtitle(
        axis,
        "Participant-level surprisal slopes with item fixed effects",
        (
            f"Negative = predicted N400 direction; {statistics['negative_slope_count']}/"
            f"{statistics['n_participants']} negative; exact two-sided p="
            f"{statistics['exact_sign_flip_p_two_sided']:.4f}"
        ),
    )
    axis.set_ylim(-0.7, group_y + 0.8)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    return _save_pair(figure, stem)


def plot_incremental_cv(
    participant_cv: pd.DataFrame,
    cv_report: dict[str, Any],
    stem: Path,
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), gridspec_kw={"width_ratios": [1.35, 0.9]})
    axis = axes[0]
    ordered = participant_cv.sort_values("participant")
    y = np.arange(len(ordered))
    participant_deltas = ordered["delta_rmse_uv"].to_numpy(dtype=float)
    participant_colors = [
        EXTENDED if value > 0 else "#D1495B" for value in participant_deltas
    ]
    axis.barh(
        y,
        participant_deltas,
        color=participant_colors,
        alpha=0.86,
        height=0.58,
    )
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks(y, ordered["participant"])
    axis.set_xlabel("RMSE reduction: base minus +surprisal (uV)")
    axis.set_title("Participant delta RMSE", loc="left", weight="bold")

    metric_axis = axes[1]
    labels = ["RMSE", "MAE"]
    metric_deltas = [cv_report["delta_rmse_uv"], cv_report["delta_mae_uv"]]
    positions = np.arange(2)
    metric_colors = [EXTENDED if value > 0 else "#D1495B" for value in metric_deltas]
    bars = metric_axis.bar(positions, metric_deltas, color=metric_colors, width=0.58)
    metric_axis.axhline(0, color=MUTED, linestyle="--", linewidth=1)
    for bar, value in zip(bars, metric_deltas, strict=True):
        metric_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.00035 if value >= 0 else -0.00035),
            f"{value:+.4f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8.5,
            color=TEXT,
        )
    metric_axis.set_xticks(positions, labels)
    metric_axis.set_ylabel("Error reduction (uV; positive is better)")
    metric_axis.set_title("Pooled error reduction", loc="left", weight="bold")
    metric_axis.grid(axis="x", visible=False)
    figure.suptitle(
        "Incremental held-out-item prediction from surprisal",
        x=0.06,
        y=1.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=TEXT,
    )
    figure.text(
        0.06,
        0.95,
        (
            f"RMSE {cv_report['base']['rmse_uv']:.4f} to "
            f"{cv_report['plus_surprisal']['rmse_uv']:.4f} uV; "
            f"{cv_report['participants_improved']}/{cv_report['n_participants']} "
            "participants improved"
        ),
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    return _save_pair(figure, stem)


def plot_permutation(
    null_table: pd.DataFrame,
    report: dict[str, Any],
    stem: Path,
) -> list[Path]:
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    values = null_table["delta_rmse_uv"].to_numpy(dtype=float)
    axis.hist(values, bins=32, color=BASE, alpha=0.72, edgecolor="white")
    observed = report["observed_delta_rmse_uv"]
    axis.axvline(observed, color="#D1495B", linewidth=2.2, label=f"Observed {observed:+.4f} uV")
    axis.axvline(0, color=TEXT, linestyle="--", linewidth=1)
    axis.set_xlabel("Delta RMSE under within-condition surprisal shuffle (uV)")
    axis.set_ylabel("Permutation count")
    _title_with_subtitle(
        axis,
        "Incremental surprisal permutation test",
        f"One-sided p = {report['p_value_one_sided']:.4f}; positive values favor surprisal.",
    )
    axis.legend(frameon=False)
    axis.grid(axis="x")
    return _save_pair(figure, stem)


def plot_predictor_correlations(correlations: pd.DataFrame, stem: Path) -> list[Path]:
    labels = {
        "surprisal_nats": "sum surprisal",
        "mean_token_surprisal_nats": "mean-token surprisal",
        "semantic_fit_low": "low semantic fit",
        "grammar_violation": "grammar violation",
        "target_char_count": "target chars",
        "target_token_count": "target tokens",
        "context_char_count": "context chars",
        "presentation_order": "trial order",
    }
    names = list(labels)
    values = correlations.loc[names, names].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(7.1, 5.8))
    image = axis.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
    axis.set_xticks(
        np.arange(len(names)),
        [labels[name] for name in names],
        rotation=42,
        ha="right",
    )
    axis.set_yticks(np.arange(len(names)), [labels[name] for name in names])
    for row in range(len(names)):
        for column in range(len(names)):
            color = "white" if abs(values[row, column]) > 0.55 else TEXT
            axis.text(
                column,
                row,
                f"{values[row, column]:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=7.7,
            )
    axis.set_title("Stimulus predictor correlations (Pearson r)", loc="left", weight="bold")
    figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03, label="r")
    axis.grid(False)
    figure.tight_layout()
    return _save_pair(figure, stem)


def plot_tokenization_diagnostics(stimuli: pd.DataFrame, stem: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 4.4))
    axis = axes[0]
    axis.scatter(
        stimuli["target_token_count"],
        stimuli["surprisal_nats"],
        c=[CONDITION_COLORS[value] for value in stimuli["condition"]],
        s=34,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.4,
    )
    axis.set_xlabel("Target token count")
    axis.set_ylabel("Summed surprisal (nats)")
    axis.set_title("Token count scaling", loc="left", weight="bold")
    axis.set_xticks(sorted(stimuli["target_token_count"].unique()))
    correlation = float(stimuli["target_token_count"].corr(stimuli["surprisal_nats"]))
    axis.text(0.03, 0.97, f"r = {correlation:.3f}", transform=axis.transAxes, va="top", color=MUTED)

    count_axis = axes[1]
    counts = (
        stimuli.groupby(["condition", "target_token_count"]).size().unstack(fill_value=0)
        .reindex(CONDITION_ORDER)
    )
    bottom = np.zeros(len(counts))
    palette = ["#5F6B73", "#168AAD", "#E3A21A", "#D1495B", "#7B4F9D"]
    for color, token_count in zip(palette, counts.columns, strict=False):
        values = counts[token_count].to_numpy(dtype=float)
        count_axis.bar(np.arange(4), values, bottom=bottom, color=color, label=str(token_count))
        bottom += values
    count_axis.set_xticks(np.arange(4), ["A", "B", "C", "D"])
    count_axis.set_ylabel("Stimulus count")
    count_axis.set_title("Token counts by condition", loc="left", weight="bold")
    count_axis.legend(title="tokens", frameon=False, fontsize=8)
    count_axis.grid(axis="x", visible=False)
    figure.suptitle(
        "Tokenizer diagnostics for displayed target eojeols",
        x=0.06,
        ha="left",
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_pair(figure, stem)


def plot_item_surprisal_contrasts(
    contrasts: pd.DataFrame,
    statistics: dict[str, Any],
    stem: Path,
) -> list[Path]:
    specifications = [
        ("semantic_low_minus_high_nats", "Semantic\nlow - high", "#168AAD"),
        (
            "grammar_violation_minus_normal_nats",
            "Grammar\nviolation - normal",
            "#D97706",
        ),
        ("interaction_nats", "Interaction", "#7B4F9D"),
    ]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    rng = np.random.default_rng(20260828)
    for index, (column, _label, color) in enumerate(specifications):
        values = contrasts[column].to_numpy(dtype=float)
        jitter = rng.normal(0, 0.055, size=len(values))
        axis.scatter(
            index + jitter,
            values,
            s=24,
            color=color,
            alpha=0.66,
            edgecolor="white",
            linewidth=0.4,
        )
        result = statistics[column]
        mean = result["mean_nats"]
        low, high = result["t_interval_95_nats"]
        axis.errorbar(
            index,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="D",
            color=TEXT,
            ecolor=TEXT,
            capsize=4,
            markersize=6,
            zorder=4,
        )
        axis.text(
            index,
            max(values.max(), high) + 0.35,
            f"mean {mean:+.2f}\np={result['monte_carlo_sign_flip_p_two_sided']:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=MUTED,
        )
    axis.axhline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_xticks(np.arange(3), [specification[1] for specification in specifications])
    axis.set_ylabel("Within-item surprisal contrast (nats)")
    lower = float(
        contrasts[
            [
                "semantic_low_minus_high_nats",
                "grammar_violation_minus_normal_nats",
                "interaction_nats",
            ]
        ].min().min()
    )
    upper = float(
        contrasts[
            [
                "semantic_low_minus_high_nats",
                "grammar_violation_minus_normal_nats",
                "interaction_nats",
            ]
        ].max().max()
    )
    axis.set_ylim(lower - 0.7, upper + 1.8)
    _title_with_subtitle(
        axis,
        "Factorial manipulation encoded by the frozen language model",
        "Dots are 30 matched items; diamonds and bars are mean and item t 95% CI.",
    )
    axis.grid(axis="x", visible=False)
    return _save_pair(figure, stem)


def _prepare_output(destination: Path, *, overwrite: bool) -> None:
    if not destination.exists():
        destination.mkdir(parents=True)
        return
    existing = list(destination.iterdir())
    if not existing:
        return
    if not overwrite:
        raise FileExistsError(f"기존 surprisal EEG 결과를 덮어쓰지 않습니다: {destination}")
    manifest_path = destination / "analysis_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"알 수 없는 비어 있지 않은 폴더는 교체하지 않습니다: {destination}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise RuntimeError(f"알 수 없는 output schema입니다: {destination}")
    shutil.rmtree(destination)
    destination.mkdir(parents=True)


def _condition_summary(stimuli: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for condition in CONDITION_ORDER:
        values = stimuli.loc[stimuli["condition"] == condition, "surprisal_nats"]
        rows.append(
            {
                "condition": condition,
                "label": CONDITION_LABELS[condition],
                "n": int(values.size),
                "mean_surprisal_nats": float(values.mean()),
                "sd_surprisal_nats": float(values.std(ddof=1)),
                "median_surprisal_nats": float(values.median()),
            }
        )
    return rows


def _write_documents(
    destination: Path,
    *,
    summary: dict[str, Any],
    model_manifest: dict[str, Any],
) -> list[Path]:
    slope = summary["participant_slope_primary"]
    cv = summary["incremental_item_cv"]
    permutation = summary["surprisal_permutation"]
    semantic_manipulation = summary["item_surprisal_factorial"][
        "semantic_low_minus_high_nats"
    ]
    grammar_manipulation = summary["item_surprisal_factorial"][
        "grammar_violation_minus_normal_nats"
    ]
    slope_interpretation = (
        "surprisal이 높을수록 N400이 더 음의 방향이라는 참가자 수준 결과가 관찰되었다"
        if slope["mean_slope_uv_per_sd"] < 0
        else "평균 slope는 예측한 음의 방향이 아니었다"
    )
    cv_interpretation = (
        "surprisal 추가가 문항 홀드아웃 예측 오차를 줄였다"
        if cv["delta_rmse_uv"] > 0
        else "surprisal 추가가 문항 홀드아웃 예측 오차를 줄이지 못했다"
    )
    results = f"""# LLM surprisal 추가 분석 결과

## 분석 지위

이 분석은 기존 ERP 및 Classifier V2 결과를 확인한 뒤 추가한 **post-hoc 탐색 분석**이다.
기존 결과를 덮어쓰지 않고 `surprisal-v001`에 별도로 보존했다.

## 언어모델 점수

- 모델: `{model_manifest['model']['model_id']}`
- 고정 revision: `{model_manifest['model']['revision']}`
- 1차 지표: 문맥 뒤에 실제로 표시된 표적 어절 전체의 summed surprisal (natural log)
- 조사 처리: `이/가/을/를`을 포함한 표시 어절 전체를 점수화하고 문법 조건, 어절 길이,
  tokenizer token 수를 회귀에서 통제했다.

## 참가자 수준 N400 회귀

- 분석 가능 N400 trial: {summary['n_eeg_rows']:,}개
- 참가자: {summary['n_participants']}명
- 평균 slope: {slope['mean_slope_uv_per_sd']:+.4f} uV / 1 SD surprisal
- participant t 95% CI: [{slope['t_interval_95_uv_per_sd'][0]:+.4f},
  {slope['t_interval_95_uv_per_sd'][1]:+.4f}]
- 음의 slope: {slope['negative_slope_count']}/{slope['n_participants']}명
- exact two-sided sign-flip p: {slope['exact_sign_flip_p_two_sided']:.5f}

따라서 {slope_interpretation}. 다만 n=6의 post-hoc 결과이므로 확인적 검정으로 표현하지 않는다.

## LLM이 포착한 자극 조작

- 의미 적합성 low-high: {semantic_manipulation['mean_nats']:+.4f} nats,
  item sign-flip p={semantic_manipulation['monte_carlo_sign_flip_p_two_sided']:.5f}
- 문법 위반-normal: {grammar_manipulation['mean_nats']:+.4f} nats,
  item sign-flip p={grammar_manipulation['monte_carlo_sign_flip_p_two_sided']:.5f}

즉 frozen LM surprisal은 설계된 조건 차이를 포착했다. 그러나 이것은 조건을 통제한 뒤
surprisal이 참가자 N400의 추가 trial 변동까지 설명했다는 뜻은 아니다.

## 문항 홀드아웃 예측

- base RMSE: {cv['base']['rmse_uv']:.4f} uV
- base + surprisal RMSE: {cv['plus_surprisal']['rmse_uv']:.4f} uV
- delta RMSE: {cv['delta_rmse_uv']:+.4f} uV (양수일수록 개선)
- 개선 참가자: {cv['participants_improved']}/{cv['n_participants']}명
- within-condition surprisal permutation p: {permutation['p_value_one_sided']:.5f}

{cv_interpretation}. 이 평가는 참가자를 홀드아웃한 것이 아니라 **문항을 홀드아웃**한
현재 코호트 내 추가 설명력 분석이다.

## 해석 경계

- 참가자 수가 6명이므로 최소 exact two-sided p는 모든 방향이 같을 때 .03125다.
- 모든 참가자가 같은 고정 자극 순서를 보았으므로 순서와 자극을 완전히 분리할 수 없다.
- summed surprisal은 어절 token 수의 영향을 받으므로 token 수와 글자 수를 통제하고
  mean-token surprisal 민감도 결과도 함께 저장했다.
- base LM 점수는 인간 cloze probability 또는 독립적인 semantic rating을 대체하지 않는다.
"""
    captions = """# Surprisal 그림 캡션

**Figure 1. 조건별 표적 어절 surprisal.** 네 2x2 조건의 실제 표시 표적 어절을 frozen
base causal LM으로 점수화했다. 점은 문항, 마름모는 조건 평균이다.

**Figure 2. 자극별 surprisal과 N400.** 각 문항의 보존된 참가자 N400 평균과 raw
surprisal 관계를 나타낸다. 추론은 이 raw 상관이 아니라 참가자별 통제 회귀를 사용한다.

**Figure 3. 참가자별 surprisal slope.** 의미 조건, 문법 조건, interaction, 표적 길이,
token 수, 순서, 조사 형태 및 item fixed effects를 통제한 참가자별 계수다.

**Figure 4. 문항 홀드아웃 추가 예측력.** 조건·길이·순서·참가자 정보를 포함한 base
모델과 surprisal 추가 모델의 5-fold held-out-item 예측 오차를 비교한다.

**Figure 5. Surprisal permutation.** 조건별 분포를 보존한 채 문항 사이 surprisal을
섞어 만든 delta-RMSE 귀무분포다.

**Figure 6. 예측변수 상관.** surprisal, 조건, 길이, token 수, 순서 간 Pearson 상관이다.

**Figure 7. Tokenizer 진단.** summed surprisal과 표적 token 수의 관계 및 조건별 token
수 분포를 나타낸다.

**Figure 8. Item-paired surprisal 조작 효과.** 동일 item의 네 조건을 짝지어 의미
low-high, 문법 violation-normal 및 interaction 대비를 계산했다.
"""
    methods = """# Surprisal 분석 재현 방법

```bash
cd emotiv-n400-study
.venv/bin/brainviz-surprisal-score --config config/surprisal.observed.toml
.venv/bin/brainviz-surprisal-analysis --config config/surprisal.observed.toml
```

재실행 시 기존 결과는 기본적으로 보존된다. 의도적으로 같은 version을 다시 만들 때만
두 명령 모두에 `--overwrite`를 사용한다. 모델 ID만 바꾸지 말고 model revision도 함께
고정해야 한다.
"""
    outputs = []
    for name, content in {
        "RESULTS_KO.md": results,
        "FIGURE_CAPTIONS_KO.md": captions,
        "REPRODUCE_KO.md": methods,
    }.items():
        path = destination / name
        path.write_text(content.strip() + "\n", encoding="utf-8")
        outputs.append(path)
    return outputs


def run_surprisal_analysis(
    config: SurprisalConfig,
    *,
    overwrite: bool = False,
    permutations: int | None = None,
) -> dict[str, Any]:
    destination = config.analysis_output_root
    _prepare_output(destination, overwrite=overwrite)
    figures = destination / "figures"
    tables = destination / "tables"
    machine = destination / "machine-readable"
    for directory in (figures, tables, machine):
        directory.mkdir(parents=True, exist_ok=True)

    scores, score_manifest = load_scored_stimuli(config)
    if not config.model_ready_path.is_file():
        raise FileNotFoundError(config.model_ready_path)
    model_ready = pd.read_csv(config.model_ready_path, sep="\t")
    dataset = build_eeg_surprisal_dataset(model_ready, scores)
    stimulus_table = stimulus_level_table(dataset, scores)
    item_contrasts = item_surprisal_contrasts(stimulus_table)
    item_contrast_report = item_contrast_statistics(
        item_contrasts,
        seed=config.random_seed,
    )

    primary_slopes = fit_participant_slopes(dataset, item_fixed_effects=True)
    sensitivity_slopes = fit_participant_slopes(dataset, item_fixed_effects=False)
    mean_token_slopes = fit_participant_slopes(
        dataset,
        item_fixed_effects=True,
        score_column="z_mean_token_surprisal",
    )
    if not primary_slopes["full_rank"].all():
        bad = primary_slopes.loc[~primary_slopes["full_rank"], "participant"].tolist()
        raise RuntimeError(f"primary participant regression is rank deficient: {bad}")
    primary_statistics = participant_slope_statistics(
        primary_slopes["surprisal_slope_uv_per_sd"]
    )
    sensitivity_statistics = participant_slope_statistics(
        sensitivity_slopes["surprisal_slope_uv_per_sd"]
    )
    mean_token_statistics = participant_slope_statistics(
        mean_token_slopes["surprisal_slope_uv_per_sd"]
    )

    cv_report, predictions, x_base, y, folds = evaluate_incremental_item_cv(
        dataset,
        item_folds=config.item_folds,
        alpha=config.ridge_alpha,
    )
    participant_cv = (
        predictions.groupby("participant", as_index=False)
        .apply(
            lambda frame: pd.Series(
                {
                    "n_trials": len(frame),
                    "base_rmse_uv": float(
                        np.sqrt(
                            np.mean(
                                (frame["amplitude_uv"] - frame["prediction_base_uv"]) ** 2
                            )
                        )
                    ),
                    "plus_surprisal_rmse_uv": float(
                        np.sqrt(
                            np.mean(
                                (
                                    frame["amplitude_uv"]
                                    - frame["prediction_plus_surprisal_uv"]
                                )
                                ** 2
                            )
                        )
                    ),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    participant_cv["delta_rmse_uv"] = (
        participant_cv["base_rmse_uv"] - participant_cv["plus_surprisal_rmse_uv"]
    )
    permutation_count = permutations if permutations is not None else config.permutations
    permutation_report, permutation_table = run_surprisal_permutation_test(
        dataset,
        x_base=x_base,
        y=y,
        folds=folds,
        base_rmse=cv_report["base"]["rmse_uv"],
        observed_delta_rmse=cv_report["delta_rmse_uv"],
        alpha=config.ridge_alpha,
        permutations=permutation_count,
        seed=config.random_seed,
    )
    pearson, spearman = predictor_correlations(stimulus_table)

    condition_summary = _condition_summary(stimulus_table)
    summary = {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "posthoc_exploratory_small_sample",
        "participants": sorted(dataset["participant"].astype(str).unique().tolist()),
        "n_participants": int(dataset["participant"].nunique()),
        "n_eeg_rows": len(dataset),
        "n_scored_stimuli": len(scores),
        "n_stimuli_with_retained_eeg": int(stimulus_table["mean_n400_uv"].notna().sum()),
        "condition_surprisal": condition_summary,
        "item_surprisal_factorial": item_contrast_report,
        "participant_slope_primary": primary_statistics,
        "participant_slope_no_item_fe_sensitivity": sensitivity_statistics,
        "participant_slope_mean_token_sensitivity": mean_token_statistics,
        "incremental_item_cv": cv_report,
        "surprisal_permutation": permutation_report,
        "key_correlations": {
            "surprisal_vs_semantic_fit_low": float(
                pearson.loc["surprisal_nats", "semantic_fit_low"]
            ),
            "surprisal_vs_grammar_violation": float(
                pearson.loc["surprisal_nats", "grammar_violation"]
            ),
            "surprisal_vs_target_token_count": float(
                pearson.loc["surprisal_nats", "target_token_count"]
            ),
            "surprisal_vs_stimulus_mean_n400": float(
                stimulus_table[["surprisal_nats", "mean_n400_uv"]].dropna().corr().iloc[0, 1]
            ),
        },
        "interpretation_boundary": [
            "post-hoc exploratory analysis",
            "n=6 participant-level population unit",
            "all participants received the same fixed item order",
            "held-out-item CV does not test held-out-participant generalization",
            "full target eojeol surprisal includes the displayed case particle",
        ],
    }

    table_outputs = {
        "eeg_surprisal_trials.tsv": dataset,
        "stimulus_surprisal_with_n400.tsv": stimulus_table,
        "participant_surprisal_slopes.tsv": primary_slopes,
        "participant_surprisal_slopes_no_item_fe.tsv": sensitivity_slopes,
        "participant_mean_token_surprisal_slopes.tsv": mean_token_slopes,
        "item_cv_predictions.tsv": predictions,
        "participant_item_cv.tsv": participant_cv,
        "surprisal_permutation.tsv": permutation_table,
        "item_surprisal_contrasts.tsv": item_contrasts,
        "predictor_pearson_correlations.tsv": pearson.reset_index(names="predictor"),
        "predictor_spearman_correlations.tsv": spearman.reset_index(names="predictor"),
    }
    written: list[Path] = []
    for name, table in table_outputs.items():
        path = tables / name
        table.to_csv(path, sep="\t", index=False)
        written.append(path)
    summary_path = machine / "surprisal_eeg_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    written.append(summary_path)

    _configure_plotting()
    figure_outputs: list[Path] = []
    figure_outputs.extend(
        plot_surprisal_by_condition(
            stimulus_table, figures / "01_surprisal_by_condition"
        )
    )
    figure_outputs.extend(
        plot_surprisal_vs_n400(stimulus_table, figures / "02_surprisal_vs_n400")
    )
    figure_outputs.extend(
        plot_participant_slopes(
            primary_slopes,
            primary_statistics,
            figures / "03_participant_surprisal_slopes",
        )
    )
    figure_outputs.extend(
        plot_incremental_cv(participant_cv, cv_report, figures / "04_incremental_item_cv")
    )
    figure_outputs.extend(
        plot_permutation(
            permutation_table,
            permutation_report,
            figures / "05_surprisal_permutation",
        )
    )
    figure_outputs.extend(
        plot_predictor_correlations(pearson, figures / "06_predictor_collinearity")
    )
    figure_outputs.extend(
        plot_tokenization_diagnostics(stimulus_table, figures / "07_tokenization_diagnostics")
    )
    figure_outputs.extend(
        plot_item_surprisal_contrasts(
            item_contrasts,
            item_contrast_report,
            figures / "08_item_surprisal_factorial_effects",
        )
    )
    written.extend(figure_outputs)
    written.extend(
        _write_documents(destination, summary=summary, model_manifest=score_manifest)
    )

    source_paths = [
        config.path,
        config.model_ready_path,
        config.scoring_output_root / "stimulus_surprisal.tsv",
        config.scoring_output_root / "token_surprisal.jsonl",
        config.scoring_output_root / "surprisal_manifest.json",
    ]
    manifest_path = destination / "analysis_manifest.json"
    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "status": summary["status"],
        "analysis_contract_sha256": _sha256_text(
            json.dumps(
                {
                    "primary_score": "summed target eojeol surprisal_nats",
                    "primary_outcome": "retained target-locked N400 mean amplitude",
                    "population_unit": "participant",
                    "primary_inference": "item-FE participant slopes + exact sign flip",
                    "incremental_validation": "five-fold held-out item Ridge CV",
                    "permutation": "within-condition shared trial surprisal shuffle",
                },
                sort_keys=True,
            )
        ),
        "summary": summary,
        "sources": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in source_paths
        ],
        "artifacts": [
            {
                "path": str(path.relative_to(destination)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(set(written))
        ],
        "outputs": {
            "root": str(destination),
            "summary": str(summary_path),
            "figures": [str(path) for path in figure_outputs],
            "tables": [str(tables / name) for name in table_outputs],
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    checksum_paths = sorted(
        path for path in destination.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt"
    )
    checksum_path = destination / "SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(destination)}\n"
            for path in checksum_paths
        ),
        encoding="utf-8",
    )
    manifest["outputs"]["manifest"] = str(manifest_path)
    manifest["outputs"]["checksums"] = str(checksum_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join frozen-LM surprisal to retained EEG and run exploratory analyses"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--permutations", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_surprisal_analysis(
            load_surprisal_config(args.config),
            overwrite=args.overwrite,
            permutations=args.permutations,
        )
    except (FileExistsError, FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(report["outputs"]["root"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
