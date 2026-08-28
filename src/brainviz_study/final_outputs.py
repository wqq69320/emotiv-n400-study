from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .plot_only import build_plot_only_collection
from .results_report import (
    MUTED,
    TEXT,
    _configure_plotting,
    _save_slide,
    _slide_figure,
)

PRIMARY_MODEL_FALLBACK = "roi_mean_uncalibrated"
SEMANTIC_COLOR = "#168AAD"
GRAMMAR_COLOR = "#D97706"
BASELINE_COLOR = "#89959E"
ACCENT_COLOR = "#D1495B"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primary_model(v2: dict[str, Any]) -> str:
    return str(v2.get("primary_model", PRIMARY_MODEL_FALLBACK))


def _primary_classifier(v2: dict[str, Any], target: str) -> dict[str, Any]:
    return v2["targets"][target]["models"][_primary_model(v2)]


def build_main_results_table(
    metrics: dict[str, Any],
    classifier_v2: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    erp_specs = (
        (
            "N400 semantic fit",
            "n400",
            "semantic low minus high",
            "direction-consistent exploratory effect",
        ),
        (
            "P600 grammar",
            "p600",
            "violation minus normal",
            "inconclusive participant-level effect",
        ),
    )
    for outcome, key, contrast, interpretation in erp_specs:
        stats = metrics["primary_metrics"][key]["participant_statistics"]
        low, high = stats["t_interval_95_uv"]
        rows.append(
            {
                "analysis_family": "ERP",
                "outcome": outcome,
                "contrast_or_target": contrast,
                "estimate": stats["mean_uv"],
                "unit": "uV",
                "interval_type": "participant t 95% interval",
                "interval_low": low,
                "interval_high": high,
                "inference_test": "exact participant sign-flip",
                "p_value": stats["exact_sign_flip_p_two_sided"],
                "direction_count": stats["direction_count"],
                "n_participants": stats["n_participants"],
                "interpretation": interpretation,
            }
        )

    for target in ("semantic", "grammar"):
        baseline = metrics["classification"][target]
        rows.append(
            {
                "analysis_family": "classifier_v1_baseline",
                "outcome": f"{target} single-trial",
                "contrast_or_target": target,
                "estimate": baseline["balanced_accuracy"],
                "unit": "balanced_accuracy",
                "interval_type": "",
                "interval_low": np.nan,
                "interval_high": np.nan,
                "inference_test": "within-participant label permutation",
                "p_value": baseline["permutation_p_balanced_accuracy"],
                "direction_count": np.nan,
                "n_participants": metrics["n_participants"],
                "interpretation": "chance-level baseline",
            }
        )

        optimized = _primary_classifier(classifier_v2, target)
        inference = optimized["participant_inference"]
        low, high = inference["t_interval_95"]
        item_test = classifier_v2["targets"][target]["item_pair_permutation"]
        rows.append(
            {
                "analysis_family": "classifier_v2_posthoc",
                "outcome": f"{target} single-trial",
                "contrast_or_target": target,
                "estimate": optimized["macro_participant_balanced_accuracy"],
                "unit": "balanced_accuracy",
                "interval_type": "participant t 95% interval",
                "interval_low": low,
                "interval_high": high,
                "inference_test": "exact participant sign-flip vs 0.5",
                "p_value": inference["exact_sign_flip_p_vs_chance"],
                "direction_count": inference["participants_above_chance"],
                "n_participants": inference["n_participants"],
                "interpretation": (
                    "post-hoc above-chance tendency; "
                    f"cohort item-pair permutation p={item_test['p_value']:.4g}"
                ),
            }
        )
    return pd.DataFrame(rows)


def build_participant_results_table(
    participant_qc: pd.DataFrame,
    classifier_folds: pd.DataFrame,
    *,
    primary_model: str,
) -> pd.DataFrame:
    required_qc = {
        "participant",
        "target_retained_fraction",
        "predicate_retained_fraction",
        "n400_semantic_effect_uv",
        "p600_grammar_effect_uv",
    }
    missing = required_qc - set(participant_qc.columns)
    if missing:
        raise ValueError(f"participant QC columns are missing: {sorted(missing)}")

    primary = classifier_folds[
        (classifier_folds["model"].astype(str) == primary_model)
        & (classifier_folds["validation"].astype(str) == "nested_leave_one_participant_out")
    ].copy()
    if primary.empty:
        raise ValueError(f"classifier fold table has no primary model: {primary_model}")
    duplicated = primary.duplicated(["target", "held_out_participant"])
    if duplicated.any():
        raise ValueError("classifier fold table has duplicate primary participant folds")

    scores = primary.pivot(
        index="held_out_participant",
        columns="target",
        values="balanced_accuracy",
    ).rename_axis(index="participant", columns=None)
    expected_targets = {"semantic", "grammar"}
    if expected_targets - set(scores.columns):
        raise ValueError("classifier fold table must contain semantic and grammar targets")
    scores = scores.rename(
        columns={
            "semantic": "semantic_v2_balanced_accuracy",
            "grammar": "grammar_v2_balanced_accuracy",
        }
    ).reset_index()

    columns = [
        "participant",
        "target_retained_fraction",
        "predicate_retained_fraction",
        "n400_semantic_effect_uv",
        "p600_grammar_effect_uv",
    ]
    result = participant_qc[columns].merge(scores, on="participant", validate="one_to_one")
    if len(result) != len(participant_qc):
        raise ValueError("participant QC and classifier folds do not cover the same participants")
    result["semantic_v2_above_chance"] = result["semantic_v2_balanced_accuracy"] > 0.5
    result["grammar_v2_above_chance"] = result["grammar_v2_balanced_accuracy"] > 0.5
    return result.sort_values("participant").reset_index(drop=True)


def _annotate_bars(axis: Any, bars: Any, *, digits: int = 3) -> None:
    for bar in bars:
        value = float(bar.get_height())
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.007,
            f"{value:.{digits}f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )


def _plot_classifier_v2(
    metrics: dict[str, Any],
    classifier_v2: dict[str, Any],
    participant_results: pd.DataFrame,
    *,
    output_path: Path,
) -> list[str]:
    participants = participant_results["participant"].astype(str).tolist()
    figure = _slide_figure(
        "Classifier V2 validation",
        (
            "Descriptive improvement with limited population evidence. The primary model "
            "uses one prespecified ROI-window feature."
        ),
        participants=participants,
        data_kind="observed",
    )
    grid = figure.add_gridspec(
        2,
        2,
        left=0.06,
        right=0.96,
        bottom=0.15,
        top=0.79,
        hspace=0.42,
        wspace=0.27,
    )

    gain_axis = figure.add_subplot(grid[0, 0])
    x = np.arange(2)
    width = 0.34
    baseline_values = [
        metrics["classification"][target]["balanced_accuracy"] for target in ("semantic", "grammar")
    ]
    optimized_values = [
        _primary_classifier(classifier_v2, target)["macro_participant_balanced_accuracy"]
        for target in ("semantic", "grammar")
    ]
    baseline_bars = gain_axis.bar(
        x - width / 2,
        baseline_values,
        width,
        color=BASELINE_COLOR,
        label="V1 baseline",
    )
    optimized_bars = gain_axis.bar(
        x + width / 2,
        optimized_values,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        label="V2 primary",
    )
    gain_axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    gain_axis.set_xticks(x, ["Semantic", "Grammar"])
    gain_axis.set_ylim(0.45, 0.69)
    gain_axis.set_ylabel("Balanced accuracy")
    gain_axis.set_title("V1 to V2 single-trial improvement", loc="left", weight="bold")
    gain_axis.grid(axis="y")
    gain_axis.legend(frameon=False, fontsize=8, loc="upper left")
    _annotate_bars(gain_axis, baseline_bars)
    _annotate_bars(gain_axis, optimized_bars)
    for index, (old, new) in enumerate(zip(baseline_values, optimized_values, strict=True)):
        gain_axis.text(
            index,
            0.46,
            f"+{(new - old) * 100:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.5,
            weight="bold",
            color=ACCENT_COLOR,
        )

    participant_axis = figure.add_subplot(grid[0, 1])
    xp = np.arange(len(participants))
    semantic_scores = participant_results["semantic_v2_balanced_accuracy"].to_numpy()
    grammar_scores = participant_results["grammar_v2_balanced_accuracy"].to_numpy()
    participant_axis.scatter(
        xp - 0.10,
        semantic_scores,
        s=55,
        color=SEMANTIC_COLOR,
        edgecolor="white",
        linewidth=0.8,
        label="Semantic",
        zorder=3,
    )
    participant_axis.scatter(
        xp + 0.10,
        grammar_scores,
        s=55,
        color=GRAMMAR_COLOR,
        edgecolor="white",
        linewidth=0.8,
        label="Grammar",
        zorder=3,
    )
    participant_axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    participant_axis.axhline(semantic_scores.mean(), color=SEMANTIC_COLOR, linewidth=1.1, alpha=0.8)
    participant_axis.axhline(grammar_scores.mean(), color=GRAMMAR_COLOR, linewidth=1.1, alpha=0.8)
    participant_axis.set_xticks(xp, participants)
    participant_axis.set_ylim(0.40, 0.80)
    participant_axis.set_ylabel("Held-out participant BA")
    participant_axis.set_title("Primary V2 participant folds", loc="left", weight="bold")
    participant_axis.grid(axis="y")
    participant_axis.legend(frameon=False, fontsize=8, loc="lower right")

    stress_axis = figure.add_subplot(grid[1, 0])
    participant_only = [
        _primary_classifier(classifier_v2, target)["macro_participant_balanced_accuracy"]
        for target in ("semantic", "grammar")
    ]
    crossed = [
        classifier_v2["targets"][target]["crossed_participant_item"][
            "macro_participant_balanced_accuracy"
        ]
        for target in ("semantic", "grammar")
    ]
    first = stress_axis.bar(
        x - width / 2,
        participant_only,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        alpha=0.95,
        label="Participant held out",
    )
    second = stress_axis.bar(
        x + width / 2,
        crossed,
        width,
        color=[SEMANTIC_COLOR, GRAMMAR_COLOR],
        alpha=0.45,
        hatch="//",
        label="Participant + item held out",
    )
    stress_axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    stress_axis.set_xticks(x, ["Semantic", "Grammar"])
    stress_axis.set_ylim(0.48, 0.70)
    stress_axis.set_ylabel("Macro participant BA")
    stress_axis.set_title("Generalization stress test", loc="left", weight="bold")
    stress_axis.grid(axis="y")
    stress_axis.legend(frameon=False, fontsize=8, loc="upper left")
    _annotate_bars(stress_axis, first)
    _annotate_bars(stress_axis, second)

    pseudo_axis = figure.add_subplot(grid[1, 1])
    trials = np.array([1, 5, 10])
    model_names = {
        "none": _primary_model(classifier_v2),
        "batch": "roi_mean_batch_centered",
    }
    for target, color in (("semantic", SEMANTIC_COLOR), ("grammar", GRAMMAR_COLOR)):
        for calibration, linestyle in (("none", "-"), ("batch", ":")):
            model_name = model_names[calibration]
            calibration_label = "no calibration" if calibration == "none" else "batch centered"
            one_trial = classifier_v2["targets"][target]["models"][model_name][
                "macro_participant_balanced_accuracy"
            ]
            pseudotrials = classifier_v2["targets"][target]["pseudotrials"][model_name]
            values = [
                one_trial,
                pseudotrials["5"]["median_macro_participant_balanced_accuracy"],
                pseudotrials["10"]["median_macro_participant_balanced_accuracy"],
            ]
            pseudo_axis.plot(
                trials,
                values,
                marker="o",
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=f"{target.title()} ({calibration_label})",
            )
    pseudo_axis.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    pseudo_axis.set_xticks(trials)
    pseudo_axis.set_ylim(0.48, 0.84)
    pseudo_axis.set_xlabel("Trials averaged per pseudo-trial")
    pseudo_axis.set_ylabel("Macro participant BA")
    pseudo_axis.set_title("SNR sensitivity", loc="left", weight="bold")
    pseudo_axis.grid(axis="y")
    pseudo_axis.legend(frameon=False, fontsize=7.3, loc="upper left", ncol=2)

    semantic_p = _primary_classifier(classifier_v2, "semantic")["participant_inference"][
        "exact_sign_flip_p_vs_chance"
    ]
    grammar_p = _primary_classifier(classifier_v2, "grammar")["participant_inference"][
        "exact_sign_flip_p_vs_chance"
    ]
    figure.text(
        0.06,
        0.035,
        (
            f"Population-level exact p: semantic={semantic_p:.4f}, grammar={grammar_p:.4f}. "
            "V2 is post-hoc; pseudo-trials estimate batch/condition decoding, not independent "
            "single-trial performance."
        ),
        fontsize=8.2,
        color=MUTED,
    )
    return _save_slide(figure, output_path)


def _participant_evidence_axis(
    axis: Any,
    participant_results: pd.DataFrame,
    *,
    value_column: str,
    color: str,
    title: str,
    ylabel: str,
    reference: float,
    mean: float,
    interval: tuple[float, float],
    p_value: float,
    direction_text: str,
) -> None:
    participants = participant_results["participant"].astype(str).tolist()
    values = participant_results[value_column].to_numpy(dtype=float)
    x = np.arange(len(participants))
    mean_x = len(participants) + 0.7
    axis.axhline(reference, color=MUTED, linestyle="--", linewidth=1)
    axis.scatter(
        x,
        values,
        s=58,
        color=color,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    axis.errorbar(
        [mean_x],
        [mean],
        yerr=[[mean - interval[0]], [interval[1] - mean]],
        fmt="D",
        color=TEXT,
        markerfacecolor=color,
        markeredgecolor="white",
        markersize=7,
        capsize=5,
        linewidth=1.5,
        zorder=4,
    )
    axis.set_xticks([*x, mean_x], [*participants, "Mean"])
    axis.set_xlim(-0.6, mean_x + 0.65)
    axis.set_ylabel(ylabel)
    axis.set_title(title, loc="left", weight="bold")
    axis.set_title(
        f"exact p={p_value:.4f} | {direction_text}",
        loc="right",
        fontsize=8,
        color=MUTED,
    )
    axis.grid(axis="y")


def _plot_evidence_overview(
    metrics: dict[str, Any],
    classifier_v2: dict[str, Any],
    participant_results: pd.DataFrame,
    *,
    output_path: Path,
) -> list[str]:
    participants = participant_results["participant"].astype(str).tolist()
    figure = _slide_figure(
        "Participant-level evidence overview",
        "ERP effects are primary; Classifier V2 is a post-hoc exploratory secondary analysis.",
        participants=participants,
        data_kind="observed",
    )
    grid = figure.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.96,
        bottom=0.13,
        top=0.79,
        hspace=0.40,
        wspace=0.24,
    )

    n400 = metrics["primary_metrics"]["n400"]["participant_statistics"]
    p600 = metrics["primary_metrics"]["p600"]["participant_statistics"]
    semantic = _primary_classifier(classifier_v2, "semantic")
    grammar = _primary_classifier(classifier_v2, "grammar")

    _participant_evidence_axis(
        figure.add_subplot(grid[0, 0]),
        participant_results,
        value_column="n400_semantic_effect_uv",
        color=ACCENT_COLOR,
        title="N400 semantic effect",
        ylabel="Mean amplitude difference (uV)",
        reference=0.0,
        mean=n400["mean_uv"],
        interval=tuple(n400["t_interval_95_uv"]),
        p_value=n400["exact_sign_flip_p_two_sided"],
        direction_text=f"{n400['direction_count']}/{n400['n_participants']} expected",
    )
    _participant_evidence_axis(
        figure.add_subplot(grid[0, 1]),
        participant_results,
        value_column="p600_grammar_effect_uv",
        color="#7A5195",
        title="P600 grammar effect",
        ylabel="Mean amplitude difference (uV)",
        reference=0.0,
        mean=p600["mean_uv"],
        interval=tuple(p600["t_interval_95_uv"]),
        p_value=p600["exact_sign_flip_p_two_sided"],
        direction_text=f"{p600['direction_count']}/{p600['n_participants']} expected",
    )
    semantic_inference = semantic["participant_inference"]
    _participant_evidence_axis(
        figure.add_subplot(grid[1, 0]),
        participant_results,
        value_column="semantic_v2_balanced_accuracy",
        color=SEMANTIC_COLOR,
        title="V2 semantic single-trial LOSO",
        ylabel="Held-out participant BA",
        reference=0.5,
        mean=semantic["macro_participant_balanced_accuracy"],
        interval=tuple(semantic_inference["t_interval_95"]),
        p_value=semantic_inference["exact_sign_flip_p_vs_chance"],
        direction_text=(
            f"{semantic_inference['participants_above_chance']}/"
            f"{semantic_inference['n_participants']} above chance"
        ),
    )
    grammar_inference = grammar["participant_inference"]
    _participant_evidence_axis(
        figure.add_subplot(grid[1, 1]),
        participant_results,
        value_column="grammar_v2_balanced_accuracy",
        color=GRAMMAR_COLOR,
        title="V2 grammar single-trial LOSO",
        ylabel="Held-out participant BA",
        reference=0.5,
        mean=grammar["macro_participant_balanced_accuracy"],
        interval=tuple(grammar_inference["t_interval_95"]),
        p_value=grammar_inference["exact_sign_flip_p_vs_chance"],
        direction_text=(
            f"{grammar_inference['participants_above_chance']}/"
            f"{grammar_inference['n_participants']} above chance"
        ),
    )
    figure.text(
        0.065,
        0.057,
        (
            "Interpretation boundary: n=6. N400 is direction-consistent; P600 is inconclusive. "
            "Classifier V2 improves descriptively but does not confirm population generalization."
        ),
        fontsize=8.3,
        color=MUTED,
    )
    return _save_slide(figure, output_path)


def _copy_pair(source_stem: Path, destination_stem: Path) -> list[Path]:
    outputs: list[Path] = []
    destination_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        source = source_stem.with_suffix(suffix)
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = destination_stem.with_suffix(suffix)
        shutil.copy2(source, destination)
        outputs.append(destination)
    return outputs


def _format_p(value: float) -> str:
    return f"{value:.4f}" if value >= 0.001 else "<0.001"


def _write_text_documents(
    destination: Path,
    *,
    analysis_id: str,
    research_summary: dict[str, Any],
    metrics: dict[str, Any],
    classifier_v2: dict[str, Any],
) -> list[Path]:
    n400 = metrics["primary_metrics"]["n400"]["participant_statistics"]
    p600 = metrics["primary_metrics"]["p600"]["participant_statistics"]
    semantic = _primary_classifier(classifier_v2, "semantic")
    grammar = _primary_classifier(classifier_v2, "grammar")
    semantic_item_p = classifier_v2["targets"]["semantic"]["item_pair_permutation"]["p_value"]
    grammar_item_p = classifier_v2["targets"]["grammar"]["item_pair_permutation"]["p_value"]
    n_input = research_summary["input_epoch_rows"]
    n_ready = research_summary["model_ready_epoch_rows"]
    ready_percent = research_summary["model_ready_fraction"] * 100
    semantic_inference = semantic["participant_inference"]
    grammar_inference = grammar["participant_inference"]
    v1_semantic = metrics["classification"]["semantic"]["balanced_accuracy"]
    v1_grammar = metrics["classification"]["grammar"]["balanced_accuracy"]
    pseudo_semantic = classifier_v2["targets"]["semantic"]["pseudotrials"][
        "roi_mean_batch_centered"
    ]["5"]["median_macro_participant_balanced_accuracy"]
    pseudo_grammar = classifier_v2["targets"]["grammar"]["pseudotrials"]["roi_mean_batch_centered"][
        "5"
    ]["median_macro_participant_balanced_accuracy"]

    readme = f"""# BrainViz 최종 결과 패키지

- 분석 ID: `{analysis_id}`
- 참가자: {", ".join(research_summary["participants"])} (n={research_summary["n_participants"]})
- 포함 epoch: {n_ready}/{n_input} ({ready_percent:.1f}%)
- 상태: 소표본 탐색 연구

## 디렉터리

- `figures/main/`: 발표 본문에 사용할 핵심 그림
- `figures/supplementary/`: 방법 검토와 질의응답용 보조 그림
- `figures/plots/core/`: 슬라이드 요소를 제외한 핵심 plot PNG/SVG
- `figures/plots/supplementary/`: 슬라이드 요소를 제외한 보조 plot PNG/SVG
- `tables/`: 핵심 결과 및 참가자별 결과 TSV
- `machine-readable/`: 원 분석 JSON과 예측 결과
- `RESULTS_KO.md`: 결과 파트에 사용할 한글 서술
- `FIGURE_CAPTIONS_KO.md`: 그림별 한글 캡션
- `PLOT_ONLY_INDEX_KO.md`: 독립 plot 파일 목록
- `PRESENTATION_GUIDE_KO.md`: 발표에서 사용할 권장 순서
- `final_package_manifest.json`, `SHA256SUMS.txt`: 출처와 파일 무결성

## 결론 우선순위

1. N400 의미 적합성 효과가 6명 모두 예상 방향이었다.
2. P600 문법 효과는 개인차가 커 현재 자료로 확정하기 어렵다.
3. V2 분류는 기술적으로 chance를 웃돌았지만 참가자 일반화 검정은 p=.0625이며 post-hoc이다.

V1 분류 그림은 기준선 비교를 위해 보조 그림으로만 보존한다. 기존 `09_validation_summary`는
V2 이전 요약이므로 이 최종 패키지에는 포함하지 않는다.
"""
    results = f"""# 연구 결과

## 분석 자료

P001-P006 총 6명의 관측 EEG를 분석했다. 자동 artifact 기준과 영상 기반 움직임 및 휴식
중첩 제외를 적용한 뒤 target/predicate epoch {n_input}개 중 {n_ready}개
({ready_percent:.1f}%)가 분석에 포함되었다. 표본 수가 작으므로 모든 추론은 탐색적으로
해석한다.

## ERP 주 결과

표적어 onset 후 300-500 ms의 후방 ROI(P7, P8, O1, O2)에서 낮은 의미 적합성 조건은
높은 의미 적합성 조건보다 평균 {abs(n400["mean_uv"]):.2f} uV 더 음성이었다
(low-high M={n400["mean_uv"]:.2f} uV, participant t 95% interval
[{n400["t_interval_95_uv"][0]:.2f}, {n400["t_interval_95_uv"][1]:.2f}], exact sign-flip
p={_format_p(n400["exact_sign_flip_p_two_sided"])}). 효과 방향은 6명 모두 일치했다.
이는 현재 표본에서 의미 적합성과 N400 사이의 방향 일관된 관계를 보여주지만 독립 표본
재현이 필요하다.

마지막 술어 onset 후 500-800 ms의 문법 위반 효과는 평균 {p600["mean_uv"]:.2f} uV였다
(violation-normal participant t 95% interval [{p600["t_interval_95_uv"][0]:.2f},
{p600["t_interval_95_uv"][1]:.2f}], exact sign-flip
p={_format_p(p600["exact_sign_flip_p_two_sided"])}).
예상 방향은 6명 중 {p600["direction_count"]}명에서 나타났으므로 P600 효과는 현재 자료로
확정하지 않는다.

## 머신러닝 보조 결과

기존 56특징 V1의 LOSO balanced accuracy는 의미 {v1_semantic:.3f}, 문법
{v1_grammar:.3f}로 chance 수준이었다.
ROI 평균 1개와 강한 규제를 사용한 post-hoc V2에서 참가자별 macro balanced accuracy는
의미 {semantic["macro_participant_balanced_accuracy"]:.3f}, 문법
{grammar["macro_participant_balanced_accuracy"]:.3f}로 상승했다. 두 과제 모두 6명 중 5명이
chance를 넘었지만 참가자 수준 exact p는 각각
{semantic_inference["exact_sign_flip_p_vs_chance"]:.4f}와
{grammar_inference["exact_sign_flip_p_vs_chance"]:.4f}였다. 따라서 성능 향상과
above-chance 경향은 보고할 수 있으나 새로운 참가자에 대한 일반화를 통계적으로 확인했다고
표현하지 않는다.

문항쌍 구조를 보존한 현재 코호트 내 permutation p는 의미 {_format_p(semantic_item_p)}였고,
문법 {_format_p(grammar_item_p)}이었다. 이는 현재 참가자와 자극 안에서 EEG와 조건 사이의
연관성이 있음을 지지하지만 참가자 모집단 검정을 대체하지 않는다. 5-trial batch-centered
pseudo-trial 성능은 의미
{pseudo_semantic:.3f}, 문법 {pseudo_grammar:.3f}였으며,
이는 단일 trial 예측이 아니라 조건 수준 평균화와 session calibration을 포함한 결과다.

## 해석 경계

- n=6이고 모든 참가자가 동일한 고정 문장 순서를 보았다.
- EPOC X에는 Cz/Pz/CPz가 없어 후방 적응형 ROI를 사용했다.
- P002/P005/P006은 원 sample payload를 보존한 framing 복구 XDF를 사용했다.
- V2는 V1 관측 결과를 확인한 뒤 설계한 post-hoc 분석이다.
- ERP를 주 결과로, 머신러닝을 탐색적 보조 결과로 제시한다.
"""
    captions = """# 그림 캡션

## 본문 그림

**Figure 1. 데이터 처리와 품질 관리.** XDF의 EEG와 marker를 공통 LSL 시간축으로
정렬하고, 고정 전처리와 영상 움직임 제외를 거쳐 분석 파생물을 생성한 과정이다. 막대는
참가자별 target 및 predicate epoch 보존율을 나타낸다.

**Figure 2. 표적어 onset 기준 N400.** 네 실험 조건과 의미 적합성 주효과의 후방 ROI
ERP를 나타낸다. 음전위는 위쪽이며 회색 영역은 300-500 ms 측정창이다. 최종 추론은
참가자별 low-high 평균과 exact sign-flip 검정을 기준으로 한다.

**Figure 3. 술어 onset 기준 P600.** 네 조건과 문법 위반 주효과의 후방 ROI ERP다.
회색 영역은 500-800 ms 측정창이다. 평균은 양의 방향이지만 참가자별 방향 일치가 4/6이고
exact p=.125이므로 확정적 효과로 해석하지 않는다.

**Figure 4. 참가자별 ERP 효과.** 각 참가자의 N400 의미 효과와 P600 문법 효과 및
trial-bootstrap 구간을 제시한다. N400은 6명 모두 음의 방향이고 P600은 개인차가 크다.

**Figure 5. Classifier V2 검증.** V1과 V2의 단일 trial 성능, 참가자별 외부 fold,
참가자와 문항 동시 홀드아웃, pseudo-trial SNR 민감도를 함께 제시한다. V2는 post-hoc이며
인구 일반화 exact p는 두 과제 모두 .0625다.

**Figure 6. 참가자 수준 근거 요약.** ERP 두 효과와 V2 분류 두 과제를 동일한
참가자 단위로 비교한다. 검은 마름모와 오차막대는 평균과 participant t 95% interval이다.

## 보조 그림

**Supplementary Figure 1.** 2x2 조건별 평균 진폭과 interaction.
**Supplementary Figure 2.** N400 및 P600 효과의 14채널 두피 분포.
**Supplementary Figure 3.** 스펙트럼 품질, baseline noise, split-half reliability.
**Supplementary Figure 4.** 56특징 V1 baseline 분류기의 ROC 및 permutation null.
**Supplementary Figure 5.** V2 전체 후보 모델과 pseudo-trial 벤치마크.
"""
    presentation = """# 결과 발표 사용 가이드

## 최소 구성

1. `01_pipeline_qc`: 분석 자료가 어떻게 보존·제외되었는지 설명
2. `02_n400_erp`: 주 결과로 가장 오래 설명
3. `03_p600_erp`: 평균 효과와 불확실성을 함께 설명
4. `05_classifier_v2`: V1 대비 개선과 post-hoc 한계를 동시에 설명
5. `06_evidence_overview`: 결론 슬라이드에서 네 결과를 한 번에 정리

## 질의응답용

- 개인차 질문: `04_participant_erp_effects`
- 전극 위치 질문: `supplementary/02_effect_topographies`
- 신호 품질 질문: `supplementary/03_spectral_quality_reliability`
- 기존 chance 결과 질문: `supplementary/04_classifier_v1_baseline`
- 모델 후보와 pseudo-trial 질문: `supplementary/05_classifier_v2_full_benchmark`

## 발표 문장

> 의미 적합성이 낮은 표적어는 6명 모두에서 더 음의 N400을 보였습니다. 문법 위반의
> P600은 평균적으로 양의 방향이었지만 개인차가 커 확정하기 어렵습니다. 머신러닝은
> ROI 기반 V2에서 약 0.62까지 개선되었으나, 참가자 일반화 검정은 p=.0625이고
> post-hoc 분석이므로 탐색적 결과로 보고합니다.

`P600이 유의했다`, `머신러닝 일반화가 확인됐다`, `pseudo-trial 정확도가 단일 trial
정확도다`라는 표현은 사용하지 않는다.
"""

    documents = {
        "README.md": readme,
        "RESULTS_KO.md": results,
        "FIGURE_CAPTIONS_KO.md": captions,
        "PRESENTATION_GUIDE_KO.md": presentation,
    }
    outputs = []
    for name, content in documents.items():
        path = destination / name
        path.write_text(content.strip() + "\n", encoding="utf-8")
        outputs.append(path)
    return outputs


def _relative_to_project(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _prepare_destination(destination: Path, *, overwrite: bool) -> None:
    if not destination.exists():
        destination.mkdir(parents=True)
        return
    existing = list(destination.iterdir())
    if not existing:
        return
    if not overwrite:
        raise FileExistsError(f"final package already exists: {destination}")
    manifest_path = destination / "final_package_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            "refusing to replace a non-empty directory without a final package manifest: "
            f"{destination}"
        )
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != "brainviz.final_results_package.v1":
        raise RuntimeError(f"refusing to replace an unknown output directory: {destination}")
    shutil.rmtree(destination)
    destination.mkdir(parents=True)


def copy_surprisal_extension(
    *,
    source_root: Path,
    destination: Path,
    expected_participants: list[str],
) -> tuple[dict[str, Any], set[Path]]:
    manifest_path = source_root / "analysis_manifest.json"
    summary_path = source_root / "machine-readable/surprisal_eeg_summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"surprisal extension is incomplete: {source_root}")
    manifest = _read_json(manifest_path)
    summary = _read_json(summary_path)
    if manifest.get("schema") != "brainviz.surprisal_eeg_analysis.v1":
        raise ValueError("unsupported surprisal extension schema")
    if summary.get("participants") != expected_participants:
        raise ValueError("surprisal and observed result participant lists differ")

    figure_destination = destination / "figures/plots/surprisal"
    table_destination = destination / "tables/surprisal"
    machine_destination = destination / "machine-readable/surprisal"
    for directory in (figure_destination, table_destination, machine_destination):
        directory.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    source_files: set[Path] = set()
    for source in sorted((source_root / "figures").glob("*")):
        if source.suffix.lower() not in {".png", ".svg"}:
            continue
        target = figure_destination / source.name
        shutil.copy2(source, target)
        copied.append(target)
        source_files.add(source)
    for source in sorted((source_root / "tables").glob("*.tsv")):
        target = table_destination / source.name
        shutil.copy2(source, target)
        copied.append(target)
        source_files.add(source)

    machine_sources = [manifest_path, summary_path, source_root / "SHA256SUMS.txt"]
    for source in machine_sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        target = machine_destination / source.name
        shutil.copy2(source, target)
        copied.append(target)
        source_files.add(source)

    document_names = {
        "RESULTS_KO.md": "SURPRISAL_RESULTS_KO.md",
        "FIGURE_CAPTIONS_KO.md": "SURPRISAL_FIGURE_CAPTIONS_KO.md",
        "REPRODUCE_KO.md": "SURPRISAL_REPRODUCE_KO.md",
    }
    for source_name, target_name in document_names.items():
        source = source_root / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / target_name
        shutil.copy2(source, target)
        copied.append(target)
        source_files.add(source)

    return (
        {
            "analysis_id": source_root.name,
            "status": summary["status"],
            "figures": [
                str(path.relative_to(destination))
                for path in copied
                if path.parent == figure_destination
            ],
            "tables": [
                str(path.relative_to(destination))
                for path in copied
                if path.parent == table_destination
            ],
            "summary": str(
                (machine_destination / summary_path.name).relative_to(destination)
            ),
        },
        source_files,
    )


def build_final_package(
    *,
    project_root: str | Path,
    analysis_id: str,
    output_root: str | Path | None = None,
    surprisal_analysis_id: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    results_root = root / "data/derivatives/results-observed" / analysis_id
    model_root = root / "data/derivatives/model-ready-observed" / analysis_id
    destination = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else root / "data/derivatives/final-observed" / analysis_id
    )
    _prepare_destination(destination, overwrite=overwrite)

    source_paths = {
        "metrics": results_root / "metrics_summary.json",
        "classifier_v2": results_root / "classifier_v2_metrics.json",
        "research_summary": results_root / "research_results_summary.json",
        "participant_qc": results_root / "participant_qc_metrics.tsv",
        "classifier_v2_folds": results_root / "classifier_v2_fold_metrics.tsv",
        "model_manifest": model_root / "manifest.json",
        "participant_retention": model_root / "participant_retention.tsv",
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    metrics = _read_json(source_paths["metrics"])
    classifier_v2 = _read_json(source_paths["classifier_v2"])
    research_summary = _read_json(source_paths["research_summary"])
    if metrics.get("data_classification") != "observed":
        raise ValueError("final package accepts observed results only")
    if metrics.get("participants") != classifier_v2.get("participants"):
        raise ValueError("metrics and Classifier V2 participant lists differ")
    if metrics.get("participants") != research_summary.get("participants"):
        raise ValueError("metrics and research summary participant lists differ")

    participant_qc = pd.read_csv(source_paths["participant_qc"], sep="\t")
    classifier_folds = pd.read_csv(source_paths["classifier_v2_folds"], sep="\t")
    main_results = build_main_results_table(metrics, classifier_v2)
    participant_results = build_participant_results_table(
        participant_qc,
        classifier_folds,
        primary_model=_primary_model(classifier_v2),
    )

    main_dir = destination / "figures/main"
    supplementary_dir = destination / "figures/supplementary"
    tables_dir = destination / "tables"
    machine_dir = destination / "machine-readable"
    for directory in (main_dir, supplementary_dir, tables_dir, machine_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source_main = (
        ("01_pipeline_provenance_qc", "01_pipeline_qc"),
        ("02_erp_n400", "02_n400_erp"),
        ("03_erp_p600", "03_p600_erp"),
        ("05_participant_effect_forest", "04_participant_erp_effects"),
    )
    for source_name, destination_name in source_main:
        _copy_pair(results_root / source_name, main_dir / destination_name)

    _configure_plotting()
    _plot_classifier_v2(
        metrics,
        classifier_v2,
        participant_results,
        output_path=main_dir / "05_classifier_v2.png",
    )
    _plot_evidence_overview(
        metrics,
        classifier_v2,
        participant_results,
        output_path=main_dir / "06_evidence_overview.png",
    )

    plot_only = build_plot_only_collection(
        project_root=root,
        analysis_id=analysis_id,
        destination=destination,
        metrics=metrics,
        classifier_v2=classifier_v2,
        participant_qc=participant_qc,
        participant_results=participant_results,
    )

    source_supplementary = (
        ("04_factorial_condition_effects", "01_factorial_condition_effects"),
        ("06_effect_topographies", "02_effect_topographies"),
        ("07_spectral_quality_reliability", "03_spectral_quality_reliability"),
        ("08_classifier_validation", "04_classifier_v1_baseline"),
        ("classifier_v2_benchmark", "05_classifier_v2_full_benchmark"),
    )
    for source_name, destination_name in source_supplementary:
        _copy_pair(results_root / source_name, supplementary_dir / destination_name)

    main_results_path = tables_dir / "main_results.tsv"
    participant_results_path = tables_dir / "participant_results.tsv"
    main_results.to_csv(main_results_path, sep="\t", index=False)
    participant_results.to_csv(participant_results_path, sep="\t", index=False)

    table_sources = (
        results_root / "participant_condition_metrics.tsv",
        results_root / "participant_contrasts.tsv",
        results_root / "participant_forest_intervals.tsv",
        results_root / "participant_qc_metrics.tsv",
        results_root / "channel_baseline_noise.tsv",
        results_root / "classifier_v2_fold_metrics.tsv",
        model_root / "participant_retention.tsv",
    )
    for source in table_sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, tables_dir / source.name)

    machine_sources = (
        results_root / "metrics_summary.json",
        results_root / "classifier_v2_metrics.json",
        results_root / "classifier_v2_predictions.tsv",
        results_root / "research_results_summary.json",
        model_root / "manifest.json",
    )
    for source in machine_sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, machine_dir / source.name)

    _write_text_documents(
        destination,
        analysis_id=analysis_id,
        research_summary=research_summary,
        metrics=metrics,
        classifier_v2=classifier_v2,
    )

    surprisal_extension: dict[str, Any] | None = None
    surprisal_sources: set[Path] = set()
    if surprisal_analysis_id is not None:
        surprisal_root = (
            root
            / "data/derivatives/results-surprisal-observed"
            / surprisal_analysis_id
        )
        surprisal_extension, surprisal_sources = copy_surprisal_extension(
            source_root=surprisal_root,
            destination=destination,
            expected_participants=metrics["participants"],
        )

    artifact_paths = sorted(
        path
        for path in destination.rglob("*")
        if path.is_file() and path.name not in {"final_package_manifest.json", "SHA256SUMS.txt"}
    )
    manifest = {
        "schema": "brainviz.final_results_package.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "analysis_id": analysis_id,
        "data_classification": "observed",
        "status": "exploratory_small_sample",
        "participants": metrics["participants"],
        "primary_result": "N400 semantic low-minus-high effect",
        "secondary_results": [
            "P600 grammar violation-minus-normal effect",
            "Classifier V2 post-hoc single-trial LOSO",
            *(
                ["Frozen-LM surprisal post-hoc exploratory extension"]
                if surprisal_extension is not None
                else []
            ),
        ],
        "excluded_from_final_set": {
            "09_validation_summary.png/svg": (
                "pre-V2 summary retained in source results but omitted to prevent stale "
                "classifier reporting"
            )
        },
        "sources": [
            {
                "path": _relative_to_project(path, root),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(
                set(source_paths.values())
                | set(table_sources)
                | set(machine_sources)
                | surprisal_sources
            )
        ],
        "artifacts": [
            {
                "path": str(path.relative_to(destination)),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in artifact_paths
        ],
        "outputs": {
            "root": str(destination),
            "main_figures": [
                str(path.relative_to(destination))
                for path in sorted(main_dir.iterdir())
                if path.is_file()
            ],
            "plot_only": {
                category: [
                    {
                        "id": item["id"],
                        "title": item["title"],
                        "files": [
                            str(Path(path).relative_to(destination)) for path in item["files"]
                        ],
                    }
                    for item in items
                ]
                for category, items in plot_only.items()
            },
            "main_results_table": str(main_results_path.relative_to(destination)),
            "participant_results_table": str(participant_results_path.relative_to(destination)),
            "surprisal_extension": surprisal_extension,
        },
    }
    manifest_path = destination / "final_package_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    checksum_paths = sorted(
        path for path in destination.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt"
    )
    checksum_path = destination / "SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.relative_to(destination)}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    manifest["outputs"]["manifest"] = str(manifest_path)
    manifest["outputs"]["checksums"] = str(checksum_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the versioned final observed-results package"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--surprisal-analysis-id")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = build_final_package(
            project_root=args.project_root,
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            surprisal_analysis_id=args.surprisal_analysis_id,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(report["outputs"]["root"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
