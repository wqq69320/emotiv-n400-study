from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from .analysis_config import AnalysisConfig, ConditionDefinition, load_analysis_config


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"출력할 cohort 행이 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def discover_feature_files(root: Path) -> list[Path]:
    return sorted(root.glob("sub-*/ses-*/eeg/*_trial_features.tsv"))


def condition_contrasts(
    condition_means: dict[str, float],
    definitions: tuple[ConditionDefinition, ...],
) -> dict[str, float]:
    missing = [
        definition.name for definition in definitions if definition.name not in condition_means
    ]
    if missing:
        raise ValueError(f"condition mean이 없습니다: {missing}")

    def average_matching(*, semantic_fit: str | None = None, grammar: str | None = None) -> float:
        values = [
            condition_means[definition.name]
            for definition in definitions
            if (semantic_fit is None or definition.semantic_fit == semantic_fit)
            and (grammar is None or definition.grammar == grammar)
        ]
        if not values:
            raise ValueError(
                f"condition contrast cell이 없습니다: semantic={semantic_fit}, grammar={grammar}"
            )
        return fmean(values)

    semantic = average_matching(semantic_fit="low") - average_matching(semantic_fit="high")
    grammar = average_matching(grammar="violation") - average_matching(grammar="normal")
    interaction = (
        average_matching(semantic_fit="low", grammar="violation")
        - average_matching(semantic_fit="low", grammar="normal")
        - average_matching(semantic_fit="high", grammar="violation")
        + average_matching(semantic_fit="high", grammar="normal")
    )
    return {
        "semantic_low_minus_high_uv": semantic,
        "grammar_violation_minus_normal_uv": grammar,
        "semantic_x_grammar_uv": interaction,
    }


def _condition_mean_rows(
    feature_rows: list[dict[str, str]],
    *,
    config: AnalysisConfig,
    exclude_observer_overlap: str | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    total: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for row in feature_rows:
        key = (
            row["participant"],
            row["anchor"],
            row["window"],
            row["condition"],
        )
        total[key] += 1
        observer_overlap = (
            row.get(f"observer_overlap_{exclude_observer_overlap}", "false").casefold() == "true"
            if exclude_observer_overlap
            else False
        )
        retained = row["retained"].casefold() == "true"
        if "model_eligible" in row:
            retained = row["model_eligible"].casefold() == "true"
        if retained and row["amplitude_uv"] and not observer_overlap:
            grouped[key].append(float(row["amplitude_uv"]))

    output: list[dict[str, Any]] = []
    for key in sorted(total):
        participant, anchor, window, condition = key
        values = grouped.get(key, [])
        output.append(
            {
                "participant": participant,
                "anchor": anchor,
                "window": window,
                "condition": condition,
                "retained_trials": len(values),
                "total_trials": total[key],
                "retained_fraction": len(values) / total[key],
                "mean_amplitude_uv": fmean(values) if values else "",
            }
        )
    expected = set(config.condition_names)
    for participant in sorted({row["participant"] for row in output}):
        for window in config.windows:
            present = {
                row["condition"]
                for row in output
                if row["participant"] == participant and row["window"] == window.name
            }
            if present != expected:
                raise ValueError(
                    f"{participant}/{window.name} condition이 불완전합니다: {sorted(present)}"
                )
    return output


def _contrast_rows(
    condition_rows: list[dict[str, Any]],
    *,
    config: AnalysisConfig,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for row in condition_rows:
        if row["mean_amplitude_uv"] == "":
            continue
        key = (row["participant"], row["anchor"], row["window"])
        grouped[key][row["condition"]] = float(row["mean_amplitude_uv"])

    output: list[dict[str, Any]] = []
    for (participant, anchor, window), values in sorted(grouped.items()):
        contrasts = condition_contrasts(values, config.conditions)
        output.append(
            {
                "participant": participant,
                "anchor": anchor,
                "window": window,
                **contrasts,
            }
        )
    return output


def _leave_one_out_rows(contrast_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    participants = sorted({row["participant"] for row in contrast_rows})
    contrast_names = (
        "semantic_low_minus_high_uv",
        "grammar_violation_minus_normal_uv",
        "semantic_x_grammar_uv",
    )
    output: list[dict[str, Any]] = []
    windows = sorted({(row["anchor"], row["window"]) for row in contrast_rows})
    for anchor, window in windows:
        window_rows = [
            row for row in contrast_rows if row["anchor"] == anchor and row["window"] == window
        ]
        for excluded in participants:
            included = [row for row in window_rows if row["participant"] != excluded]
            if not included:
                continue
            output.append(
                {
                    "anchor": anchor,
                    "window": window,
                    "excluded_participant": excluded,
                    "included_n": len(included),
                    **{
                        name: fmean(float(row[name]) for row in included) for name in contrast_names
                    },
                }
            )
    return output


def _summary_stats(contrast_rows: list[dict[str, Any]]) -> dict[str, Any]:
    contrast_names = (
        "semantic_low_minus_high_uv",
        "grammar_violation_minus_normal_uv",
        "semantic_x_grammar_uv",
    )
    summary: dict[str, Any] = {}
    for anchor, window in sorted({(row["anchor"], row["window"]) for row in contrast_rows}):
        rows = [row for row in contrast_rows if row["anchor"] == anchor and row["window"] == window]
        summary[window] = {
            "anchor": anchor,
            "n_participants": len(rows),
            "contrasts": {
                name: {
                    "mean_uv": fmean(float(row[name]) for row in rows),
                    "sd_uv": stdev(float(row[name]) for row in rows) if len(rows) > 1 else None,
                    "minimum_uv": min(float(row[name]) for row in rows),
                    "maximum_uv": max(float(row[name]) for row in rows),
                    "positive_count": sum(float(row[name]) > 0 for row in rows),
                    "negative_count": sum(float(row[name]) < 0 for row in rows),
                }
                for name in contrast_names
            },
        }
    return summary


def _plot_cohort(
    condition_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    *,
    config: AnalysisConfig,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows = list(config.windows)
    figure, axes = plt.subplots(
        len(windows),
        2,
        figsize=(12, max(4, 3.8 * len(windows))),
        squeeze=False,
    )
    participants = sorted({row["participant"] for row in condition_rows})
    condition_names = list(config.condition_names)

    for row_index, window in enumerate(windows):
        condition_axis = axes[row_index, 0]
        contrast_axis = axes[row_index, 1]
        window_conditions = [row for row in condition_rows if row["window"] == window.name]
        for participant in participants:
            lookup = {
                row["condition"]: float(row["mean_amplitude_uv"])
                for row in window_conditions
                if row["participant"] == participant and row["mean_amplitude_uv"] != ""
            }
            if set(lookup) == set(condition_names):
                condition_axis.plot(
                    condition_names,
                    [lookup[condition] for condition in condition_names],
                    marker="o",
                    linewidth=0.8,
                    alpha=0.55,
                    label=participant,
                )
        group_means = [
            fmean(
                float(row["mean_amplitude_uv"])
                for row in window_conditions
                if row["condition"] == condition and row["mean_amplitude_uv"] != ""
            )
            for condition in condition_names
        ]
        condition_axis.plot(
            condition_names,
            group_means,
            color="#111111",
            marker="o",
            linewidth=2.4,
            label="group mean",
        )
        condition_axis.axhline(0, color="#888888", linewidth=0.7)
        condition_axis.invert_yaxis()
        condition_axis.set_title(f"{window.name.upper()} condition means")
        condition_axis.set_ylabel("Amplitude (uV, negative up)")
        condition_axis.legend(frameon=False, fontsize=7, ncol=2)

        window_contrasts = [row for row in contrast_rows if row["window"] == window.name]
        names = [
            ("Semantic", "semantic_low_minus_high_uv"),
            ("Grammar", "grammar_violation_minus_normal_uv"),
            ("Interaction", "semantic_x_grammar_uv"),
        ]
        for x_position, (_, field) in enumerate(names):
            values = [float(row[field]) for row in window_contrasts]
            contrast_axis.scatter([x_position] * len(values), values, alpha=0.75)
            contrast_axis.scatter(
                [x_position],
                [fmean(values)],
                color="#111111",
                marker="D",
                s=55,
                zorder=3,
            )
        contrast_axis.axhline(0, color="#777777", linewidth=0.8)
        contrast_axis.set_xticks(range(len(names)), [name for name, _ in names])
        contrast_axis.set_title(f"{window.name.upper()} participant contrasts")
        contrast_axis.set_ylabel("Contrast (uV)")

    figure.suptitle(f"BrainViz exploratory cohort summary (n={len(participants)})")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def build_cohort_report(
    *,
    config: AnalysisConfig,
    output_root: str | Path,
    excluded_participants: tuple[str, ...] = (),
    exclude_observer_overlap: str | None = None,
    model_ready_path: str | Path | None = None,
) -> dict[str, Any]:
    excluded = set(excluded_participants)
    feature_rows: list[dict[str, str]] = []
    included_files: list[Path] = []
    if model_ready_path is not None:
        path = Path(model_ready_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = _read_tsv(path)
        if not rows:
            raise ValueError(f"model-ready epoch 표가 비어 있습니다: {path}")
        if "model_eligible" not in rows[0]:
            raise ValueError(f"model_eligible 열이 없는 epoch 표입니다: {path}")
        feature_rows = [row for row in rows if row["participant"] not in excluded]
        included_files.append(path)
        input_mode = "movement_qc_epochs"
    else:
        source_files = discover_feature_files(config.study.derivatives_root)
        if not source_files:
            raise FileNotFoundError(
                f"trial feature 파일이 없습니다: {config.study.derivatives_root}"
            )
        for path in source_files:
            rows = _read_tsv(path)
            participants = {row["participant"] for row in rows}
            if len(participants) != 1:
                raise ValueError(f"feature 파일의 participant가 하나가 아닙니다: {path}")
            participant = participants.pop()
            if participant in excluded:
                continue
            feature_rows.extend(rows)
            included_files.append(path)
        input_mode = "automatic_qc_features"

    if not feature_rows:
        raise ValueError("제외 후 cohort에 사용할 epoch가 없습니다.")

    condition_rows = _condition_mean_rows(
        feature_rows,
        config=config,
        exclude_observer_overlap=exclude_observer_overlap,
    )
    contrast_rows = _contrast_rows(condition_rows, config=config)
    leave_one_out_rows = _leave_one_out_rows(contrast_rows)
    participants = sorted({row["participant"] for row in condition_rows})
    destination = Path(output_root).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    condition_path = destination / "participant_condition_means.tsv"
    contrast_path = destination / "participant_contrasts.tsv"
    leave_one_out_path = destination / "leave_one_participant_out.tsv"
    figure_path = destination / "cohort_summary.png"
    report_path = destination / "cohort_summary.json"
    _write_tsv(condition_path, condition_rows)
    _write_tsv(contrast_path, contrast_rows)
    _write_tsv(leave_one_out_path, leave_one_out_rows)
    _plot_cohort(
        condition_rows,
        contrast_rows,
        config=config,
        output_path=figure_path,
    )

    report = {
        "schema": "brainviz.cohort_summary.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "analysis_config": str(config.path),
        "participants": participants,
        "n_participants": len(participants),
        "excluded_participants": sorted(excluded),
        "excluded_observer_overlap_reference": exclude_observer_overlap,
        "input_mode": input_mode,
        "feature_files": [str(path) for path in included_files],
        "descriptive_only": True,
        "condition_definitions": [
            {
                "name": condition.name,
                "semantic_fit": condition.semantic_fit,
                "grammar": condition.grammar,
            }
            for condition in config.conditions
        ],
        "summary": _summary_stats(contrast_rows),
        "outputs": {
            "condition_means": str(condition_path),
            "contrasts": str(contrast_path),
            "leave_one_out": str(leave_one_out_path),
            "figure": str(figure_path),
        },
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BrainViz 참가자 ERP 기술통계 보고서")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/analysis.toml"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derivatives/group"),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="제외할 participant label; 여러 번 지정 가능",
    )
    parser.add_argument(
        "--exclude-observer-overlap",
        choices=("run_start", "display_ready", "block_start"),
        help="해당 시간 기준의 인간 관찰 movement와 겹치는 epoch를 sensitivity에서 제외",
    )
    parser.add_argument(
        "--model-ready-tsv",
        type=Path,
        help="model_eligible 열이 있는 all_epochs_with_qc.tsv 또는 model_ready_epochs.tsv",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_analysis_config(args.config)
        report = build_cohort_report(
            config=config,
            output_root=args.output_root,
            excluded_participants=tuple(args.exclude),
            exclude_observer_overlap=args.exclude_observer_overlap,
            model_ready_path=args.model_ready_tsv,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"participants: {report['participants']}")
    print(report["outputs"]["figure"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
