from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    iterations: int = 10_000,
    seed: int = 20260828,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(iterations, array.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha))


def bootstrap_curve_interval(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    iterations: int = 2_000,
    seed: int = 20260828,
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("curve bootstrap input must be participants x time")
    rng = np.random.default_rng(seed)
    participant_indices = rng.integers(0, array.shape[0], size=(iterations, array.shape[0]))
    means = array[participant_indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        np.quantile(means, alpha, axis=0),
        np.quantile(means, 1.0 - alpha, axis=0),
    )


def exact_sign_flip_pvalue(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return math.nan
    if array.size > 20:
        raise ValueError("exact sign-flip enumeration is limited to 20 observations")
    observed = abs(float(array.mean()))
    extreme = 0
    total = 2 ** array.size
    for signs in itertools.product((-1.0, 1.0), repeat=array.size):
        permuted = abs(float(np.mean(array * np.asarray(signs))))
        extreme += permuted >= observed - 1e-12
    return extreme / total


def paired_effect_statistics(
    values: np.ndarray,
    *,
    expected_direction: str | None = None,
    bootstrap_iterations: int = 10_000,
    seed: int = 20260828,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("effect values are empty")
    n = int(array.size)
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if n > 1 else math.nan
    se = sd / math.sqrt(n) if n > 1 else math.nan
    if n > 1:
        critical = float(stats.t.ppf(0.975, df=n - 1))
        t_ci = (mean - critical * se, mean + critical * se)
        cohen_dz = mean / sd if sd > 0 else math.inf
        correction = 1.0 - 3.0 / (4.0 * (n - 1) - 1.0) if n > 2 else 1.0
        hedges_gz = cohen_dz * correction
    else:
        t_ci = (math.nan, math.nan)
        cohen_dz = math.nan
        hedges_gz = math.nan
    bootstrap_ci = bootstrap_mean_interval(
        array,
        iterations=bootstrap_iterations,
        seed=seed,
    )
    leave_one_out = (
        np.asarray([np.delete(array, index).mean() for index in range(n)], dtype=float)
        if n > 1
        else np.asarray([mean])
    )
    if expected_direction == "negative":
        direction_count = int(np.sum(array < 0))
    elif expected_direction == "positive":
        direction_count = int(np.sum(array > 0))
    else:
        direction_count = int(np.sum(np.sign(array) == np.sign(mean)))
    return {
        "n_participants": n,
        "mean_uv": mean,
        "sd_uv": sd,
        "se_uv": se,
        "t_interval_95_uv": [float(t_ci[0]), float(t_ci[1])],
        "bootstrap_interval_95_uv": [float(bootstrap_ci[0]), float(bootstrap_ci[1])],
        "cohen_dz": float(cohen_dz),
        "hedges_gz": float(hedges_gz),
        "exact_sign_flip_p_two_sided": exact_sign_flip_pvalue(array),
        "direction_count": direction_count,
        "direction_fraction": direction_count / n,
        "minimum_uv": float(array.min()),
        "maximum_uv": float(array.max()),
        "leave_one_out_mean_range_uv": [
            float(leave_one_out.min()),
            float(leave_one_out.max()),
        ],
    }


def condition_contrast(
    condition_values: dict[str, float],
    *,
    contrast: str,
) -> float:
    required = {"SET_A", "SET_B", "SET_C", "SET_D"}
    if set(condition_values) != required:
        raise ValueError(f"factorial cells are incomplete: {sorted(condition_values)}")
    a, b, c, d = (condition_values[name] for name in ("SET_A", "SET_B", "SET_C", "SET_D"))
    if contrast == "semantic":
        return (a + b) / 2.0 - (c + d) / 2.0
    if contrast == "grammar":
        return (b + c) / 2.0 - (a + d) / 2.0
    if contrast == "interaction":
        return (b - a) - (c - d)
    raise ValueError(f"unknown contrast: {contrast}")


def stratified_trial_bootstrap(
    cells: dict[str, np.ndarray],
    *,
    contrast: str,
    iterations: int = 4_000,
    seed: int = 20260828,
) -> np.ndarray:
    required = {"SET_A", "SET_B", "SET_C", "SET_D"}
    if set(cells) != required:
        raise ValueError(f"factorial cells are incomplete: {sorted(cells)}")
    rng = np.random.default_rng(seed)
    boot_means: dict[str, np.ndarray] = {}
    for name, values in cells.items():
        array = np.asarray(values, dtype=float)
        array = array[np.isfinite(array)]
        if array.size == 0:
            raise ValueError(f"empty trial cell: {name}")
        draws = rng.choice(array, size=(iterations, array.size), replace=True)
        boot_means[name] = draws.mean(axis=1)
    return np.asarray(
        [
            condition_contrast(
                {name: float(boot_means[name][index]) for name in sorted(required)},
                contrast=contrast,
            )
            for index in range(iterations)
        ]
    )


def split_half_reliability(
    cells: dict[tuple[str, str], np.ndarray],
    *,
    iterations: int = 2_000,
    seed: int = 20260828,
) -> dict[str, Any]:
    if len(cells) < 4:
        raise ValueError(
            "split-half reliability requires at least four participant-condition cells"
        )
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    ordered = sorted(cells)
    for _ in range(iterations):
        first: list[float] = []
        second: list[float] = []
        for key in ordered:
            values = np.asarray(cells[key], dtype=float)
            values = values[np.isfinite(values)]
            if values.size < 4:
                break
            order = rng.permutation(values.size)
            split = values.size // 2
            first.append(float(values[order[:split]].mean()))
            second.append(float(values[order[split:]].mean()))
        else:
            correlation = float(np.corrcoef(first, second)[0, 1])
            if math.isfinite(correlation) and correlation > -0.999:
                estimates.append(2.0 * correlation / (1.0 + correlation))
    if not estimates:
        raise ValueError("split-half reliability could not be estimated")
    array = np.asarray(estimates)
    return {
        "method": "random stratified split-half with Spearman-Brown correction",
        "iterations_requested": iterations,
        "iterations_valid": len(array),
        "median": float(np.median(array)),
        "interval_95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
    }


def permutation_pvalue(
    observed: float,
    null_values: np.ndarray,
    *,
    comparator: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> float:
    null = np.asarray(null_values, dtype=float)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return math.nan
    comparison = comparator(null, observed) if comparator else null >= observed - 1e-12
    return float((1 + np.sum(comparison)) / (1 + null.size))
