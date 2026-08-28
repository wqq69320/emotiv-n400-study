from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis_config import MeasurementWindow, load_analysis_config
from .result_statistics import bootstrap_curve_interval
from .results_report import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    CONDITIONS,
    GRAMMAR_COLORS,
    GRID,
    MUTED,
    SEMANTIC_COLORS,
    TEXT,
    _discover_bundles,
    _effect_topography,
    _factor_curve,
    _roi_waveforms,
    _spectral_metrics,
)

SEMANTIC_COLOR = "#168AAD"
GRAMMAR_COLOR = "#D97706"
BASELINE_COLOR = "#89959E"
ACCENT_COLOR = "#D1495B"
PLOT_SIZE = (7.2, 4.8)


def _primary_model(classifier_v2: dict[str, Any]) -> str:
    return str(classifier_v2.get("primary_model", "roi_mean_uncalibrated"))


def _primary_classifier(classifier_v2: dict[str, Any], target: str) -> dict[str, Any]:
    return classifier_v2["targets"][target]["models"][_primary_model(classifier_v2)]


def _new_axis(*, figsize: tuple[float, float] = PLOT_SIZE) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=figsize, layout="constrained", facecolor="white")
    axis.set_facecolor("white")
    return figure, axis


def _style_axis(axis: Any, *, grid_axis: str | None = "y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if grid_axis is not None:
        axis.grid(axis=grid_axis, color=GRID, linewidth=0.7)
        axis.set_axisbelow(True)


def _save_plot(figure: Any, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    figure.savefig(png_path, dpi=300, facecolor="white")
    figure.savefig(svg_path, facecolor="white")
    plt.close(figure)
    return [png_path, svg_path]


def _register(
    collection: dict[str, list[dict[str, Any]]],
    category: str,
    identifier: str,
    title: str,
    paths: list[Path],
) -> None:
    collection[category].append(
        {
            "id": identifier,
            "title": title,
            "files": [str(path) for path in paths],
        }
    )


def _plot_epoch_retention(qc: pd.DataFrame, stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    participants = qc["participant"].astype(str).tolist()
    x = np.arange(len(participants))
    width = 0.34
    target = qc["target_retained_fraction"].to_numpy(dtype=float) * 100
    predicate = qc["predicate_retained_fraction"].to_numpy(dtype=float) * 100
    first = axis.bar(x - width / 2, target, width, color=SEMANTIC_COLOR, label="Target / N400")
    second = axis.bar(x + width / 2, predicate, width, color="#D1495B", label="Predicate / P600")
    axis.bar_label(first, fmt="%.0f%%", padding=3, fontsize=8)
    axis.bar_label(second, fmt="%.0f%%", padding=3, fontsize=8)
    axis.set_xticks(x, participants)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Retained epochs (%)")
    axis.set_title("Artifact and movement-QC retention", loc="left", weight="bold")
    axis.legend(frameon=False, ncol=2, loc="lower left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_marker_alignment(qc: pd.DataFrame, stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    colors = [CONDITION_COLORS[CONDITIONS[i % len(CONDITIONS)]] for i in range(len(qc))]
    x = qc["alignment_median_ms"].to_numpy(dtype=float)
    y = qc["alignment_max_ms"].to_numpy(dtype=float)
    axis.scatter(x, y, s=72, color=colors, edgecolor="white", linewidth=0.9, zorder=3)
    for participant, x_value, y_value in zip(qc["participant"], x, y, strict=True):
        axis.annotate(
            str(participant),
            (x_value, y_value),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
        )
    half_sample_ms = 1000 / (2 * float(qc["sampling_rate_nominal_hz"].median()))
    axis.axhline(
        half_sample_ms,
        color="#A33A32",
        linestyle="--",
        linewidth=1.1,
        label=f"Half-sample interval ({half_sample_ms:.3f} ms)",
    )
    axis.set_xlabel("Median marker-to-sample offset (ms)")
    axis.set_ylabel("Maximum marker-to-sample offset (ms)")
    axis.set_title("XDF marker and EEG alignment", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _configure_erp_axis(axis: Any, window: MeasurementWindow) -> None:
    axis.axvline(0, color=TEXT, linewidth=0.9)
    axis.axhline(0, color=MUTED, linewidth=0.8)
    axis.axvspan(
        window.tmin_sec * 1000,
        window.tmax_sec * 1000,
        color="#D6DDE1",
        alpha=0.45,
        label="Measurement window",
    )
    axis.set_xlabel("Time from onset (ms)")
    axis.set_ylabel("Amplitude (uV, negative up)")
    axis.invert_yaxis()
    _style_axis(axis)


def _plot_factor_erp(
    times: np.ndarray,
    curves: dict[str, np.ndarray],
    window: MeasurementWindow,
    *,
    contrast: str,
    stem: Path,
) -> list[Path]:
    figure, axis = _new_axis()
    first, second, _ = _factor_curve(curves, contrast=contrast)
    if contrast == "semantic":
        labels = ("Low semantic fit", "High semantic fit")
        colors = SEMANTIC_COLORS
        title = "N400 semantic-fit factor average"
    else:
        labels = ("Grammar violation", "Grammar normal")
        colors = GRAMMAR_COLORS
        title = "P600 grammar factor average"
    time_ms = times * 1000
    for index, (label, values, color) in enumerate(
        zip(labels, (first, second), colors, strict=True)
    ):
        low, high = bootstrap_curve_interval(values, seed=20261000 + index)
        axis.fill_between(time_ms, low, high, color=color, alpha=0.16, linewidth=0)
        axis.plot(time_ms, values.mean(axis=0), color=color, linewidth=2.2, label=label)
    _configure_erp_axis(axis, window)
    axis.set_xlim(time_ms[0], time_ms[-1])
    axis.set_title(title, loc="left", weight="bold")
    axis.legend(frameon=False, loc="lower right")
    return _save_plot(figure, stem)


def _plot_condition_erp(
    times: np.ndarray,
    curves: dict[str, np.ndarray],
    window: MeasurementWindow,
    *,
    stem: Path,
) -> list[Path]:
    figure, axis = _new_axis()
    time_ms = times * 1000
    for condition in CONDITIONS:
        values = curves[condition]
        low, high = bootstrap_curve_interval(
            values,
            seed=20261100 + CONDITIONS.index(condition),
        )
        axis.fill_between(
            time_ms,
            low,
            high,
            color=CONDITION_COLORS[condition],
            alpha=0.10,
            linewidth=0,
        )
        axis.plot(
            time_ms,
            values.mean(axis=0),
            color=CONDITION_COLORS[condition],
            linewidth=1.8,
            label=CONDITION_LABELS[condition],
        )
    _configure_erp_axis(axis, window)
    axis.set_xlim(time_ms[0], time_ms[-1])
    axis.set_title(f"{window.name.upper()} ERP by factorial condition", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    return _save_plot(figure, stem)


def _plot_forest(
    forest: pd.DataFrame,
    metrics: dict[str, Any],
    *,
    window: str,
    contrast: str,
    stem: Path,
) -> list[Path]:
    figure, axis = _new_axis()
    table = forest[(forest["window"] == window) & (forest["contrast"] == contrast)].copy()
    table = table.sort_values("participant")
    y = np.arange(len(table), 0, -1)
    estimates = table["estimate_uv"].to_numpy(dtype=float)
    lows = table["bootstrap_low_uv"].to_numpy(dtype=float)
    highs = table["bootstrap_high_uv"].to_numpy(dtype=float)
    color = ACCENT_COLOR if window == "n400" else "#7A5195"
    axis.errorbar(
        estimates,
        y,
        xerr=np.vstack((estimates - lows, highs - estimates)),
        fmt="o",
        color=color,
        ecolor=color,
        capsize=4,
        markersize=7,
        linewidth=1.5,
    )
    stats = metrics["primary_metrics"][window]["participant_statistics"]
    mean = float(stats["mean_uv"])
    interval = np.asarray(stats["t_interval_95_uv"], dtype=float)
    axis.errorbar(
        mean,
        0,
        xerr=np.asarray([[mean - interval[0]], [interval[1] - mean]]),
        fmt="D",
        color=TEXT,
        markerfacecolor=color,
        markeredgecolor="white",
        capsize=5,
        markersize=8,
        linewidth=1.8,
    )
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_yticks([*y, 0], [*table["participant"].astype(str), "Mean"])
    axis.set_xlabel("Effect (uV)")
    axis.set_title(
        "N400 semantic effect by participant"
        if window == "n400"
        else "P600 grammar effect by participant",
        loc="left",
        weight="bold",
    )
    axis.text(
        0.99,
        0.03,
        f"participant exact p = {stats['exact_sign_flip_p_two_sided']:.4f}",
        transform=axis.transAxes,
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    _style_axis(axis, grid_axis="x")
    return _save_plot(figure, stem)


def _plot_classifier_gain(
    metrics: dict[str, Any], classifier_v2: dict[str, Any], stem: Path
) -> list[Path]:
    figure, axis = _new_axis()
    targets = ("semantic", "grammar")
    x = np.arange(2)
    width = 0.34
    baseline = [metrics["classification"][target]["balanced_accuracy"] for target in targets]
    optimized = [
        _primary_classifier(classifier_v2, target)["macro_participant_balanced_accuracy"]
        for target in targets
    ]
    first = axis.bar(x - width / 2, baseline, width, color=BASELINE_COLOR, label="V1 baseline")
    second = axis.bar(
        x + width / 2,
        optimized,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        label="V2 primary",
    )
    axis.bar_label(first, fmt="%.3f", padding=3, fontsize=8)
    axis.bar_label(second, fmt="%.3f", padding=3, fontsize=8)
    axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1, label="Chance")
    axis.set_xticks(x, ["Semantic", "Grammar"])
    axis.set_ylim(0.40, 0.70)
    axis.set_ylabel("Balanced accuracy")
    axis.set_title("Single-trial classifier: V1 to V2", loc="left", weight="bold")
    axis.legend(frameon=False, ncol=3, fontsize=8, loc="lower left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_participant_folds(participant_results: pd.DataFrame, stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    participants = participant_results["participant"].astype(str).tolist()
    x = np.arange(len(participants))
    semantic = participant_results["semantic_v2_balanced_accuracy"].to_numpy(dtype=float)
    grammar = participant_results["grammar_v2_balanced_accuracy"].to_numpy(dtype=float)
    axis.scatter(x - 0.10, semantic, s=65, color=SEMANTIC_COLOR, label="Semantic", zorder=3)
    axis.scatter(x + 0.10, grammar, s=65, color=GRAMMAR_COLOR, label="Grammar", zorder=3)
    axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1, label="Chance")
    axis.axhline(semantic.mean(), color=SEMANTIC_COLOR, linewidth=1.2, alpha=0.8)
    axis.axhline(grammar.mean(), color=GRAMMAR_COLOR, linewidth=1.2, alpha=0.8)
    axis.set_xticks(x, participants)
    axis.set_ylim(0.40, 0.80)
    axis.set_ylabel("Held-out participant balanced accuracy")
    axis.set_title("Classifier V2 participant folds", loc="left", weight="bold")
    axis.legend(frameon=False, ncol=3, fontsize=8, loc="lower left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_generalization_stress(classifier_v2: dict[str, Any], stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    targets = ("semantic", "grammar")
    x = np.arange(2)
    width = 0.34
    participant_only = [
        _primary_classifier(classifier_v2, target)["macro_participant_balanced_accuracy"]
        for target in targets
    ]
    crossed = [
        classifier_v2["targets"][target]["crossed_participant_item"][
            "macro_participant_balanced_accuracy"
        ]
        for target in targets
    ]
    first = axis.bar(
        x - width / 2,
        participant_only,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        label="Participant held out",
    )
    second = axis.bar(
        x + width / 2,
        crossed,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        alpha=0.45,
        hatch="//",
        label="Participant + item held out",
    )
    axis.bar_label(first, fmt="%.3f", padding=3, fontsize=8)
    axis.bar_label(second, fmt="%.3f", padding=3, fontsize=8)
    axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    axis.set_xticks(x, ["Semantic", "Grammar"])
    axis.set_ylim(0.48, 0.70)
    axis.set_ylabel("Macro participant balanced accuracy")
    axis.set_title("Classifier generalization stress test", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_pseudotrials(classifier_v2: dict[str, Any], stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    trials = np.asarray([1, 5, 10])
    model_names = {
        "none": _primary_model(classifier_v2),
        "batch": "roi_mean_batch_centered",
    }
    for target, color in (("semantic", SEMANTIC_COLOR), ("grammar", GRAMMAR_COLOR)):
        for calibration, linestyle in (("none", "-"), ("batch", ":")):
            model_name = model_names[calibration]
            one_trial = classifier_v2["targets"][target]["models"][model_name][
                "macro_participant_balanced_accuracy"
            ]
            pseudotrials = classifier_v2["targets"][target]["pseudotrials"][model_name]
            values = [
                one_trial,
                pseudotrials["5"]["median_macro_participant_balanced_accuracy"],
                pseudotrials["10"]["median_macro_participant_balanced_accuracy"],
            ]
            label = "no calibration" if calibration == "none" else "batch centered"
            axis.plot(
                trials,
                values,
                marker="o",
                color=color,
                linestyle=linestyle,
                linewidth=2,
                label=f"{target.title()} ({label})",
            )
    axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    axis.set_xticks(trials)
    axis.set_ylim(0.48, 0.84)
    axis.set_xlabel("Trials averaged per pseudo-trial")
    axis.set_ylabel("Macro participant balanced accuracy")
    axis.set_title("Classifier SNR sensitivity", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_condition_cells(
    condition_table: pd.DataFrame, *, window: str, stem: Path
) -> list[Path]:
    figure, axis = _new_axis()
    rows = condition_table[condition_table["window"] == window]
    participants = sorted(rows["participant"].astype(str).unique())
    x = np.arange(len(CONDITIONS))
    for participant_index, participant in enumerate(participants):
        lookup = rows[rows["participant"].astype(str) == participant].set_index("condition")
        values = np.asarray(
            [lookup.loc[condition, "mean_amplitude_uv"] for condition in CONDITIONS],
            dtype=float,
        )
        axis.plot(x, values, color="#AAB4BA", alpha=0.7, linewidth=1, zorder=1)
        for index, (condition, value) in enumerate(zip(CONDITIONS, values, strict=True)):
            jitter = (participant_index - (len(participants) - 1) / 2) * 0.025
            axis.scatter(
                index + jitter,
                value,
                color=CONDITION_COLORS[condition],
                s=38,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
    means = rows.groupby("condition")["mean_amplitude_uv"].mean()
    axis.plot(
        x,
        [means[condition] for condition in CONDITIONS],
        color=TEXT,
        marker="D",
        linewidth=2.3,
        markersize=7,
        label="Group mean",
        zorder=4,
    )
    axis.axhline(0, color=MUTED, linewidth=0.8)
    axis.set_xticks(x, [condition.replace("SET_", "") for condition in CONDITIONS])
    axis.set_ylabel("Mean amplitude (uV, negative up)")
    axis.set_title(f"{window.upper()} factorial condition means", loc="left", weight="bold")
    axis.invert_yaxis()
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _plot_topography(
    effects: np.ndarray,
    info: Any,
    *,
    title: str,
    subtitle: str,
    stem: Path,
) -> list[Path]:
    import matplotlib.pyplot as plt
    import mne

    figure = plt.figure(figsize=PLOT_SIZE, facecolor="white")
    axis = figure.add_axes((0.12, 0.10, 0.68, 0.78))
    colorbar_axis = figure.add_axes((0.84, 0.18, 0.035, 0.62))
    data = effects.mean(axis=0)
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
    axis.set_title(f"{title}\n{subtitle}", weight="bold", color=TEXT, pad=12)
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Effect (uV)")
    return _save_plot(figure, stem)


def _plot_spectrum(
    frequencies: np.ndarray,
    participant_psd: np.ndarray,
    participants: list[str],
    stem: Path,
) -> list[Path]:
    figure, axis = _new_axis()
    for index, participant in enumerate(participants):
        axis.plot(
            frequencies,
            10 * np.log10(participant_psd[index]),
            color=CONDITION_COLORS[CONDITIONS[index % len(CONDITIONS)]],
            linewidth=1.4,
            alpha=0.78,
            label=participant,
        )
    axis.plot(
        frequencies,
        10 * np.log10(participant_psd.mean(axis=0)),
        color=TEXT,
        linewidth=2.5,
        label="Mean",
    )
    axis.axvspan(8, 12, color="#D9A21B", alpha=0.15, label="Alpha band")
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("PSD (dB uV^2/Hz)")
    axis.set_title("Broadband EEG spectrum", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, ncol=4)
    _style_axis(axis, grid_axis="both")
    return _save_plot(figure, stem)


def _plot_noise_heatmap(
    noise: pd.DataFrame, participants: list[str], stem: Path
) -> list[Path]:
    figure, axis = _new_axis(figsize=(8.0, 4.8))
    pivot = noise.pivot(index="participant", columns="channel", values="baseline_rms_uv")
    pivot = pivot.reindex(index=participants)
    image = axis.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd")
    axis.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(pivot.index)), pivot.index)
    axis.set_title("Baseline RMS by participant and channel", loc="left", weight="bold")
    colorbar = figure.colorbar(image, ax=axis, shrink=0.82, pad=0.02)
    colorbar.set_label("uV RMS")
    return _save_plot(figure, stem)


def _plot_reliability(reliability: dict[str, Any], stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    for y, window, color in ((1, "n400", ACCENT_COLOR), (0, "p600", "#7A5195")):
        value = float(reliability[window]["median"])
        low, high = np.asarray(reliability[window]["interval_95"], dtype=float)
        axis.errorbar(
            value,
            y,
            xerr=np.asarray([[value - low], [high - value]]),
            fmt="o",
            color=color,
            capsize=5,
            markersize=9,
            linewidth=2,
        )
        axis.text(value, y + 0.15, f"{value:.2f}", ha="center", weight="bold")
    axis.axvline(0.70, color=MUTED, linestyle="--", linewidth=1, label="0.70 reference")
    axis.set_xlim(-0.30, 1.05)
    axis.set_ylim(-0.65, 1.65)
    axis.set_yticks([0, 1], ["P600", "N400"])
    axis.set_xlabel("Spearman-Brown reliability")
    axis.set_title("Repeated stratified split-half stability", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(axis, grid_axis="x")
    return _save_plot(figure, stem)


def _plot_roc(result: dict[str, Any], *, target: str, stem: Path) -> list[Path]:
    figure, axis = _new_axis()
    color = SEMANTIC_COLOR if target == "semantic" else GRAMMAR_COLOR
    roc = result["roc_curve"]
    axis.plot(
        roc["false_positive_rate"],
        roc["true_positive_rate"],
        color=color,
        linewidth=2.4,
        label=f"LOSO AUC = {result['roc_auc']:.3f}",
    )
    axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Chance")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title(f"V1 {target} classifier ROC", loc="left", weight="bold")
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis, grid_axis="both")
    return _save_plot(figure, stem)


def _plot_permutation_null(
    result: dict[str, Any], *, target: str, stem: Path
) -> list[Path]:
    figure, axis = _new_axis()
    color = SEMANTIC_COLOR if target == "semantic" else GRAMMAR_COLOR
    null = np.asarray(result["permutation_null_balanced_accuracy"], dtype=float)
    axis.hist(null, bins=18, color="#B8C1C7", edgecolor="white")
    axis.axvline(0.5, color=MUTED, linestyle="--", linewidth=1, label="Chance")
    axis.axvline(
        result["balanced_accuracy"],
        color=color,
        linewidth=2.5,
        label=f"Observed = {result['balanced_accuracy']:.3f}",
    )
    axis.set_xlabel("Balanced accuracy")
    axis.set_ylabel("Label permutations")
    axis.set_title(f"V1 {target} permutation null", loc="left", weight="bold")
    axis.text(
        0.98,
        0.94,
        f"p = {result['permutation_p_balanced_accuracy']:.4f}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        color=TEXT,
        weight="bold",
    )
    axis.legend(frameon=False, loc="upper left")
    _style_axis(axis)
    return _save_plot(figure, stem)


def _write_index(destination: Path, collection: dict[str, list[dict[str, Any]]]) -> Path:
    lines = [
        "# Plot-only 그림 목록",
        "",
        "슬라이드 배경과 설명 카드를 제외하고 원자료에서 독립적으로 다시 그린 그림이다.",
        "각 그림은 발표 삽입용 PNG(300 dpi)와 편집 가능한 SVG를 함께 제공한다.",
        "",
    ]
    for category, heading in (("core", "핵심 plot"), ("supplementary", "보조 plot")):
        lines.extend((f"## {heading}", ""))
        for item in collection[category]:
            png = Path(item["files"][0]).relative_to(destination)
            lines.append(f"- `{png}`: {item['title']}")
        lines.append("")
    path = destination / "PLOT_ONLY_INDEX_KO.md"
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return path


def build_plot_only_collection(
    *,
    project_root: Path,
    analysis_id: str,
    destination: Path,
    metrics: dict[str, Any],
    classifier_v2: dict[str, Any],
    participant_qc: pd.DataFrame,
    participant_results: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    results_root = project_root / "data/derivatives/results-observed" / analysis_id
    model_root = project_root / "data/derivatives/model-ready-observed" / analysis_id
    core_dir = destination / "figures/plots/core"
    supplementary_dir = destination / "figures/plots/supplementary"
    core_dir.mkdir(parents=True, exist_ok=True)
    supplementary_dir.mkdir(parents=True, exist_ok=True)
    collection: dict[str, list[dict[str, Any]]] = {"core": [], "supplementary": []}

    condition_table = pd.read_csv(results_root / "participant_condition_metrics.tsv", sep="\t")
    forest = pd.read_csv(results_root / "participant_forest_intervals.tsv", sep="\t")
    config = load_analysis_config(project_root / "config/analysis.observed.toml")
    bundles = _discover_bundles(
        config,
        data_kind="observed",
        model_ready_path=model_root / "all_epochs_with_qc.tsv",
    )
    participants = [bundle.participant for bundle in bundles]
    if participants != metrics["participants"]:
        raise ValueError("plot-only inputs do not match the metrics participant order")
    windows = {window.name: window for window in config.windows}
    waveforms = {
        name: _roi_waveforms(bundles, window) for name, window in windows.items()
    }

    core_specs = [
        (
            "01_epoch_retention",
            "Epoch retention",
            _plot_epoch_retention(participant_qc, core_dir / "01_epoch_retention"),
        ),
        (
            "02_marker_alignment",
            "Marker-to-sample alignment",
            _plot_marker_alignment(participant_qc, core_dir / "02_marker_alignment"),
        ),
        (
            "03_n400_factor_erp",
            "N400 semantic-fit ERP",
            _plot_factor_erp(
                *waveforms["n400"],
                windows["n400"],
                contrast="semantic",
                stem=core_dir / "03_n400_factor_erp",
            ),
        ),
        (
            "04_p600_factor_erp",
            "P600 grammar ERP",
            _plot_factor_erp(
                *waveforms["p600"],
                windows["p600"],
                contrast="grammar",
                stem=core_dir / "04_p600_factor_erp",
            ),
        ),
        (
            "05_n400_participant_effects",
            "N400 participant effects",
            _plot_forest(
                forest,
                metrics,
                window="n400",
                contrast="semantic",
                stem=core_dir / "05_n400_participant_effects",
            ),
        ),
        (
            "06_p600_participant_effects",
            "P600 participant effects",
            _plot_forest(
                forest,
                metrics,
                window="p600",
                contrast="grammar",
                stem=core_dir / "06_p600_participant_effects",
            ),
        ),
        (
            "07_classifier_v1_v2_gain",
            "Classifier V1-to-V2 gain",
            _plot_classifier_gain(
                metrics,
                classifier_v2,
                core_dir / "07_classifier_v1_v2_gain",
            ),
        ),
        (
            "08_classifier_v2_participant_folds",
            "Classifier V2 participant folds",
            _plot_participant_folds(
                participant_results,
                core_dir / "08_classifier_v2_participant_folds",
            ),
        ),
        (
            "09_classifier_generalization_stress",
            "Classifier generalization stress test",
            _plot_generalization_stress(
                classifier_v2,
                core_dir / "09_classifier_generalization_stress",
            ),
        ),
        (
            "10_classifier_pseudotrials",
            "Classifier pseudo-trial SNR sensitivity",
            _plot_pseudotrials(classifier_v2, core_dir / "10_classifier_pseudotrials"),
        ),
    ]
    for identifier, title, paths in core_specs:
        _register(collection, "core", identifier, title, paths)

    n400_effects, n400_info = _effect_topography(
        bundles,
        windows["n400"],
        contrast="semantic",
    )
    p600_effects, p600_info = _effect_topography(
        bundles,
        windows["p600"],
        contrast="grammar",
    )
    frequencies, participant_psd, noise_table, _ = _spectral_metrics(bundles)
    supplementary_specs = [
        (
            "11_n400_four_conditions_erp",
            "N400 ERP by four conditions",
            _plot_condition_erp(
                *waveforms["n400"],
                windows["n400"],
                stem=supplementary_dir / "11_n400_four_conditions_erp",
            ),
        ),
        (
            "12_p600_four_conditions_erp",
            "P600 ERP by four conditions",
            _plot_condition_erp(
                *waveforms["p600"],
                windows["p600"],
                stem=supplementary_dir / "12_p600_four_conditions_erp",
            ),
        ),
        (
            "13_n400_factorial_means",
            "N400 factorial means",
            _plot_condition_cells(
                condition_table,
                window="n400",
                stem=supplementary_dir / "13_n400_factorial_means",
            ),
        ),
        (
            "14_p600_factorial_means",
            "P600 factorial means",
            _plot_condition_cells(
                condition_table,
                window="p600",
                stem=supplementary_dir / "14_p600_factorial_means",
            ),
        ),
        (
            "15_n400_topography",
            "N400 scalp topography",
            _plot_topography(
                n400_effects,
                n400_info,
                title="N400: low minus high semantic fit",
                subtitle="300-500 ms",
                stem=supplementary_dir / "15_n400_topography",
            ),
        ),
        (
            "16_p600_topography",
            "P600 scalp topography",
            _plot_topography(
                p600_effects,
                p600_info,
                title="P600: violation minus normal grammar",
                subtitle="500-800 ms",
                stem=supplementary_dir / "16_p600_topography",
            ),
        ),
        (
            "17_broadband_spectrum",
            "Broadband EEG spectrum",
            _plot_spectrum(
                frequencies,
                participant_psd,
                participants,
                supplementary_dir / "17_broadband_spectrum",
            ),
        ),
        (
            "18_baseline_noise_heatmap",
            "Baseline channel-noise heatmap",
            _plot_noise_heatmap(
                noise_table,
                participants,
                supplementary_dir / "18_baseline_noise_heatmap",
            ),
        ),
        (
            "19_split_half_reliability",
            "Split-half measurement stability",
            _plot_reliability(
                metrics["reliability"],
                supplementary_dir / "19_split_half_reliability",
            ),
        ),
    ]
    for target, number in (("semantic", 20), ("grammar", 22)):
        result = metrics["classification"][target]
        supplementary_specs.extend(
            [
                (
                    f"{number:02d}_v1_{target}_roc",
                    f"V1 {target} ROC",
                    _plot_roc(
                        result,
                        target=target,
                        stem=supplementary_dir / f"{number:02d}_v1_{target}_roc",
                    ),
                ),
                (
                    f"{number + 1:02d}_v1_{target}_permutation",
                    f"V1 {target} permutation null",
                    _plot_permutation_null(
                        result,
                        target=target,
                        stem=(
                            supplementary_dir
                            / f"{number + 1:02d}_v1_{target}_permutation"
                        ),
                    ),
                ),
            ]
        )
    for identifier, title, paths in supplementary_specs:
        _register(collection, "supplementary", identifier, title, paths)
    _write_index(destination, collection)
    return collection
