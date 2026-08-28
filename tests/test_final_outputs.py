from __future__ import annotations

import pandas as pd
import pytest

from brainviz_study.final_outputs import (
    build_main_results_table,
    build_participant_results_table,
    copy_surprisal_extension,
)


def _metrics_fixture() -> dict:
    def erp(mean: float, interval: list[float], p_value: float, directions: int) -> dict:
        return {
            "participant_statistics": {
                "mean_uv": mean,
                "t_interval_95_uv": interval,
                "exact_sign_flip_p_two_sided": p_value,
                "direction_count": directions,
                "n_participants": 2,
            }
        }

    return {
        "n_participants": 2,
        "primary_metrics": {
            "n400": erp(-2.0, [-3.0, -1.0], 0.5, 2),
            "p600": erp(1.0, [-2.0, 4.0], 1.0, 1),
        },
        "classification": {
            "semantic": {
                "balanced_accuracy": 0.51,
                "permutation_p_balanced_accuracy": 0.4,
            },
            "grammar": {
                "balanced_accuracy": 0.52,
                "permutation_p_balanced_accuracy": 0.3,
            },
        },
    }


def _classifier_fixture() -> dict:
    def target(score: float) -> dict:
        return {
            "models": {
                "roi_mean_uncalibrated": {
                    "macro_participant_balanced_accuracy": score,
                    "participant_inference": {
                        "t_interval_95": [score - 0.1, score + 0.1],
                        "exact_sign_flip_p_vs_chance": 0.5,
                        "participants_above_chance": 1,
                        "n_participants": 2,
                    },
                }
            },
            "item_pair_permutation": {"p_value": 0.01},
        }

    return {
        "primary_model": "roi_mean_uncalibrated",
        "targets": {"semantic": target(0.62), "grammar": target(0.63)},
    }


def test_main_results_table_separates_primary_and_posthoc_results() -> None:
    table = build_main_results_table(_metrics_fixture(), _classifier_fixture())

    assert len(table) == 6
    n400 = table[(table["analysis_family"] == "ERP") & table["outcome"].str.startswith("N400")]
    semantic = table[
        (table["analysis_family"] == "classifier_v2_posthoc")
        & (table["contrast_or_target"] == "semantic")
    ]
    assert n400.iloc[0]["estimate"] == pytest.approx(-2.0)
    assert semantic.iloc[0]["estimate"] == pytest.approx(0.62)
    assert "post-hoc" in semantic.iloc[0]["interpretation"]


def test_participant_results_table_joins_primary_loso_folds() -> None:
    qc = pd.DataFrame(
        {
            "participant": ["P001", "P002"],
            "target_retained_fraction": [0.8, 0.7],
            "predicate_retained_fraction": [0.75, 0.65],
            "n400_semantic_effect_uv": [-1.0, -2.0],
            "p600_grammar_effect_uv": [1.0, 2.0],
        }
    )
    folds = pd.DataFrame(
        [
            {
                "target": target,
                "model": "roi_mean_uncalibrated",
                "validation": "nested_leave_one_participant_out",
                "held_out_participant": participant,
                "balanced_accuracy": score,
            }
            for target, participant, score in (
                ("semantic", "P001", 0.49),
                ("semantic", "P002", 0.61),
                ("grammar", "P001", 0.55),
                ("grammar", "P002", 0.60),
            )
        ]
    )

    result = build_participant_results_table(
        qc,
        folds,
        primary_model="roi_mean_uncalibrated",
    )

    assert result["participant"].tolist() == ["P001", "P002"]
    assert result["semantic_v2_balanced_accuracy"].tolist() == [0.49, 0.61]
    assert result["semantic_v2_above_chance"].tolist() == [False, True]


def test_copy_surprisal_extension_keeps_separate_namespaces(tmp_path) -> None:
    source = tmp_path / "surprisal-v001"
    (source / "figures").mkdir(parents=True)
    (source / "tables").mkdir()
    (source / "machine-readable").mkdir()
    (source / "figures/01_plot.png").write_bytes(b"png")
    (source / "figures/01_plot.svg").write_text("<svg/>", encoding="utf-8")
    (source / "tables/results.tsv").write_text("value\n1\n", encoding="utf-8")
    (source / "analysis_manifest.json").write_text(
        '{"schema":"brainviz.surprisal_eeg_analysis.v1"}', encoding="utf-8"
    )
    (source / "machine-readable/surprisal_eeg_summary.json").write_text(
        '{"participants":["P001"],"status":"posthoc_exploratory_small_sample"}',
        encoding="utf-8",
    )
    (source / "SHA256SUMS.txt").write_text("checksums\n", encoding="utf-8")
    for name in ("RESULTS_KO.md", "FIGURE_CAPTIONS_KO.md", "REPRODUCE_KO.md"):
        (source / name).write_text(name, encoding="utf-8")
    destination = tmp_path / "final"
    destination.mkdir()

    report, sources = copy_surprisal_extension(
        source_root=source,
        destination=destination,
        expected_participants=["P001"],
    )

    assert report["analysis_id"] == "surprisal-v001"
    assert (destination / "figures/plots/surprisal/01_plot.png").is_file()
    assert (destination / "tables/surprisal/results.tsv").is_file()
    assert (destination / "SURPRISAL_RESULTS_KO.md").is_file()
    assert source / "analysis_manifest.json" in sources
