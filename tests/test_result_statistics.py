import numpy as np
import pytest

from brainviz_study.result_statistics import (
    condition_contrast,
    exact_sign_flip_pvalue,
    paired_effect_statistics,
    split_half_reliability,
)


def test_factorial_contrasts() -> None:
    cells = {"SET_A": -4.0, "SET_B": -6.0, "SET_C": 1.0, "SET_D": 3.0}

    assert condition_contrast(cells, contrast="semantic") == -7.0
    assert condition_contrast(cells, contrast="grammar") == -2.0
    assert condition_contrast(cells, contrast="interaction") == pytest.approx(0.0)


def test_exact_sign_flip_and_effect_statistics_are_participant_level() -> None:
    values = np.asarray([-3.0, -2.0, -1.0])
    result = paired_effect_statistics(values, expected_direction="negative", seed=7)

    assert exact_sign_flip_pvalue(values) == 0.25
    assert result["n_participants"] == 3
    assert result["mean_uv"] == -2.0
    assert result["direction_fraction"] == 1.0
    assert result["exact_sign_flip_p_two_sided"] == 0.25


def test_split_half_reliability_reports_corrected_distribution() -> None:
    rng = np.random.default_rng(8)
    cells = {
        (participant, condition): rng.normal(index, 0.2, size=20)
        for index, condition in enumerate(("SET_A", "SET_B", "SET_C", "SET_D"))
        for participant in ("P001", "P002", "P003")
    }

    result = split_half_reliability(cells, iterations=100, seed=9)

    assert result["iterations_valid"] == 100
    assert result["median"] > 0.8
