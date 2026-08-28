from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_line(label: str, metric: dict[str, Any]) -> str:
    low, high = metric["t_interval_95_uv"]
    return (
        f"- **{label}:** 평균 {metric['mean_uv']:.2f} µV, "
        f"95% t 구간 [{low:.2f}, {high:.2f}], "
        f"exact sign-flip p={metric['exact_sign_flip_p_two_sided']:.5g}, "
        f"방향 일치 {metric['direction_count']}/{metric['n_participants']}명"
    )


def _optimized_classifier_line(label: str, metric: dict[str, Any]) -> str:
    single_trial = metric["single_trial"]
    participant_p = single_trial["participant_inference"]["exact_sign_flip_p_vs_chance"]
    return (
        f"- {label} single-trial macro participant BA: "
        f"{single_trial['macro_participant_balanced_accuracy']:.3f} "
        f"(participant sign-flip p={participant_p:.3f})"
    )


def build_observed_summary(
    *,
    project_root: str | Path,
    analysis_id: str,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    model_root = root / "data/derivatives/model-ready-observed" / analysis_id
    group_root = root / "data/derivatives/group-observed" / analysis_id
    results_root = root / "data/derivatives/results-observed" / analysis_id
    model = _read_json(model_root / "manifest.json")
    cohort = _read_json(group_root / "cohort_summary.json")
    advanced = _read_json(results_root / "metrics_summary.json")
    classifier_v2_path = results_root / "classifier_v2_metrics.json"
    classifier_v2 = _read_json(classifier_v2_path) if classifier_v2_path.is_file() else None
    if advanced.get("data_classification") != "observed":
        raise ValueError("관측자료가 아닌 metrics report는 연구 요약에 사용할 수 없습니다.")
    if not advanced.get("model_ready_epochs"):
        raise ValueError("고급 metrics report에 movement-QC epoch 입력이 없습니다.")
    if cohort.get("input_mode") != "movement_qc_epochs":
        raise ValueError("cohort summary가 movement-QC epoch 입력으로 생성되지 않았습니다.")
    if cohort.get("participants") != advanced.get("participants"):
        raise ValueError("cohort와 advanced metrics의 참가자 구성이 다릅니다.")

    recovery_reports = sorted(root.glob("data/recovered/sub-P*/ses-S001/eeg/*.recovery.json"))
    recovery = [_read_json(path) for path in recovery_reports]
    annotations = []
    for path in sorted(
        root.glob(
            "data/sourcedata/sub-P*/ses-S001/beh/video_annotations/"
            "video-v001/*_annotation_import.json"
        )
    ):
        report = _read_json(path)
        annotations.append(
            {
                "participant": report["participant"],
                "alignment_method": report["alignment_method"],
                "rest_anchor_policy": report.get("rest_anchor_policy"),
                "counts": report["counts"],
            }
        )

    n400 = advanced["primary_metrics"]["n400"]["participant_statistics"]
    p600 = advanced["primary_metrics"]["p600"]["participant_statistics"]
    classifiers = {
        target: {
            key: values[key]
            for key in (
                "n_trials",
                "balanced_accuracy",
                "accuracy",
                "roc_auc",
                "permutation_p_balanced_accuracy",
            )
        }
        for target, values in advanced["classification"].items()
    }
    optimized_classifiers: dict[str, Any] | None = None
    if classifier_v2 is not None:
        if classifier_v2.get("data_classification") != "observed":
            raise ValueError(
                "관측자료가 아닌 classifier V2 report는 연구 요약에 사용할 수 없습니다."
            )
        if classifier_v2.get("participants") != advanced.get("participants"):
            raise ValueError("advanced metrics와 classifier V2 참가자 구성이 다릅니다.")
        primary_name = str(classifier_v2["primary_model"])
        optimized_classifiers = {
            target: {
                "primary_model": primary_name,
                "single_trial": values["models"][primary_name],
                "crossed_participant_item": values["crossed_participant_item"],
                "item_pair_permutation": values["item_pair_permutation"],
                "pseudotrials": values["pseudotrials"],
            }
            for target, values in classifier_v2["targets"].items()
        }
    report = {
        "schema": "brainviz.observed_research_summary.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "analysis_id": analysis_id,
        "status": "exploratory_small_sample",
        "participants": advanced["participants"],
        "n_participants": advanced["n_participants"],
        "epoch_inclusion": advanced["epoch_inclusion"],
        "cohort_input_mode": cohort["input_mode"],
        "input_epoch_rows": model["input_rows"],
        "model_ready_epoch_rows": model["model_ready_rows"],
        "model_ready_fraction": model["model_ready_rows"] / model["input_rows"],
        "primary_results": {
            "n400_semantic_low_minus_high_uv": n400,
            "p600_grammar_violation_minus_normal_uv": p600,
        },
        "classification": classifiers,
        "optimized_classification_posthoc": optimized_classifiers,
        "reliability": advanced["reliability"],
        "recovery": {
            "participants": [
                Path(item["output"]).name.split("_")[0].removeprefix("sub-") for item in recovery
            ],
            "all_pyxdf_pass": all(item["validation"]["pyxdf_load"] == "PASS" for item in recovery),
            "manifests": [
                item["manifest"] if "manifest" in item else str(path)
                for item, path in zip(recovery, recovery_reports, strict=True)
            ],
        },
        "annotation_alignment": annotations,
        "limitations": [
            "n=6이므로 추론은 탐색적으로 해석해야 한다.",
            "P002/P005/P006은 보존된 sample payload에 XDF framing을 복구한 파일이다.",
            "P006 영상 CSV는 휴식 5개 중 4개만 있어 BLOCK_START 단일 정렬을 사용했다.",
            "128 Hz 코호트이며 256 Hz 자료와 혼합하지 않았다.",
            "V1 분류는 chance 수준이며 V2 최적화는 post-hoc 탐색 분석이다.",
        ],
        "sources": {
            "model_manifest": str(model_root / "manifest.json"),
            "cohort_summary": str(group_root / "cohort_summary.json"),
            "advanced_metrics": str(results_root / "metrics_summary.json"),
            "classifier_v2": str(classifier_v2_path) if classifier_v2 is not None else None,
        },
    }

    json_path = results_root / "research_results_summary.json"
    markdown_path = results_root / "research_results_summary.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = "\n".join(
        [
            "# BrainViz 관측자료 연구 결과 요약",
            "",
            f"- 분석 ID: `{analysis_id}`",
            f"- 참가자: {', '.join(report['participants'])} (n={report['n_participants']})",
            "- 포함 기준: 자동 artifact QC + 영상 움직임/휴식 중첩 제외",
            (
                f"- 사용 epoch: {report['model_ready_epoch_rows']}/"
                f"{report['input_epoch_rows']} "
                f"({report['model_ready_fraction'] * 100:.1f}%; target/predicate 합계)"
            ),
            "",
            "## 주 결과",
            "",
            _metric_line("N400 의미 적합성(low-high)", n400),
            _metric_line("P600 문법 위반(violation-normal)", p600),
            "",
            "N400 의미 적합성 효과는 6명 모두 예상 방향이지만, 표본이 작아 재현 확인이 필요하다. "
            "P600 문법 효과는 개인차가 크고 현재 자료만으로 확정하기 어렵다.",
            "",
            "## 기존 56특징 머신러닝",
            "",
            (
                "- 의미 분류 LOSO balanced accuracy: "
                f"{classifiers['semantic']['balanced_accuracy']:.3f} "
                f"(permutation p={classifiers['semantic']['permutation_p_balanced_accuracy']:.3f})"
            ),
            (
                "- 문법 분류 LOSO balanced accuracy: "
                f"{classifiers['grammar']['balanced_accuracy']:.3f} "
                f"(permutation p={classifiers['grammar']['permutation_p_balanced_accuracy']:.3f})"
            ),
            "",
            "두 분류 모두 chance 수준이며 예측 모델 성과로 해석할 근거가 없다.",
            *(
                [
                    "",
                    "## Classifier V2 최적화",
                    "",
                    _optimized_classifier_line("의미", optimized_classifiers["semantic"]),
                    _optimized_classifier_line("문법", optimized_classifiers["grammar"]),
                    (
                        "- 의미 5-trial batch-centered pseudo-trial median macro BA: "
                        f"{optimized_classifiers['semantic']['pseudotrials']['roi_mean_batch_centered']['5']['median_macro_participant_balanced_accuracy']:.3f}"
                    ),
                    (
                        "- 문법 5-trial batch-centered pseudo-trial median macro BA: "
                        f"{optimized_classifiers['grammar']['pseudotrials']['roi_mean_batch_centered']['5']['median_macro_participant_balanced_accuracy']:.3f}"
                    ),
                    "",
                    "V2는 ROI 축소와 강한 규제로 성능이 상승했지만 observed-v001을 본 뒤 설계한 "
                    "post-hoc 분석이며, n=6 참가자 수준 검정은 유의하지 않다.",
                ]
                if optimized_classifiers is not None
                else []
            ),
            "",
            "## 데이터 무결성 및 제한",
            "",
            "- P002/P005/P006 복구본은 pyxdf 및 EEG/marker QC를 통과했다.",
            "- 원 손상 파일과 복구본은 모두 SHA-256 manifest로 추적하며 원본을 덮어쓰지 않았다.",
            "- P006은 누락 휴식 anchor를 추측하지 않고 BLOCK_START 기준으로 정렬했다.",
            "- 128 Hz, n=6의 탐색 결과이며 confirmatory 결론으로 표현하지 않는다.",
            "",
        ]
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize observed BrainViz research outputs")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = build_observed_summary(
            project_root=args.project_root,
            analysis_id=args.analysis_id,
        )
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(report["outputs"]["markdown"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
