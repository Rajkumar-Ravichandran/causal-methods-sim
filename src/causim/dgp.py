"""Data-generating processes with known average treatment effects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioMeta:
    name: str
    true_ate: float
    assumption_note: str


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _validate_sample_size(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")


def _validate_did_dimensions(n_units: int, n_periods: int) -> None:
    if isinstance(n_units, bool) or not isinstance(n_units, int) or n_units < 2:
        raise ValueError("n_units must be an integer of at least 2")
    if isinstance(n_periods, bool) or not isinstance(n_periods, int) or n_periods < 2:
        raise ValueError("n_periods must be an integer of at least 2")


def meta_randomized() -> ScenarioMeta:
    return ScenarioMeta(
        name="randomized",
        true_ate=2.0,
        assumption_note="Treatment is fully randomized; difference in means is unbiased.",
    )


def generate_randomized(n: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, ScenarioMeta]:
    _validate_sample_size(n)
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    meta = meta_randomized()
    t = rng.binomial(1, 0.5, size=n)
    y0 = rng.normal(0, 1, size=n)
    y = y0 + meta.true_ate * t + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame({"treatment": t, "outcome": y})
    return df, meta


def meta_confounded() -> ScenarioMeta:
    return ScenarioMeta(
        name="confounded",
        true_ate=1.5,
        assumption_note="Unobserved selection into treatment; naive contrast is biased.",
    )


def generate_confounded(n: int = 8000, seed: int = 0) -> tuple[pd.DataFrame, ScenarioMeta]:
    _validate_sample_size(n)
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    meta = meta_confounded()
    x = rng.normal(0, 1, size=n)
    prop = 1 / (1 + np.exp(-(0.8 * x)))
    t = rng.binomial(1, prop)
    y = meta.true_ate * t + 2.0 * x + rng.normal(0, 1, size=n)
    df = pd.DataFrame({"treatment": t, "confounder": x, "outcome": y})
    return df, meta


def meta_did() -> ScenarioMeta:
    return ScenarioMeta(
        name="did",
        true_ate=3.0,
        assumption_note="Parallel trends for treated and control in the absence of treatment.",
    )


def generate_did(
    n_units: int = 400, n_periods: int = 6, seed: int = 0
) -> tuple[pd.DataFrame, ScenarioMeta]:
    _validate_did_dimensions(n_units, n_periods)
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    meta = meta_did()
    rows: list[dict] = []
    for unit in range(n_units):
        treated = 1 if unit < n_units // 2 else 0
        unit_fe = rng.normal(0, 2)
        trend = rng.normal(0.1, 0.05)
        for period in range(n_periods):
            post = 1 if period >= n_periods // 2 else 0
            treat_effect = meta.true_ate * treated * post
            y = unit_fe + trend * period + treat_effect + rng.normal(0, 0.5)
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": treated,
                    "post": post,
                    "outcome": y,
                }
            )
    return pd.DataFrame(rows), meta


def meta_did_violation() -> ScenarioMeta:
    return ScenarioMeta(
        name="did_violation",
        true_ate=3.0,
        assumption_note="Treated units have a differential pre-trend; DiD is biased.",
    )


def generate_did_violation(
    n_units: int = 400, n_periods: int = 6, seed: int = 0
) -> tuple[pd.DataFrame, ScenarioMeta]:
    _validate_did_dimensions(n_units, n_periods)
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    meta = meta_did_violation()
    rows: list[dict] = []
    for unit in range(n_units):
        treated = 1 if unit < n_units // 2 else 0
        unit_fe = rng.normal(0, 2)
        trend = 0.1 + (0.15 if treated else 0.0)
        for period in range(n_periods):
            post = 1 if period >= n_periods // 2 else 0
            treat_effect = meta.true_ate * treated * post
            y = unit_fe + trend * period + treat_effect + rng.normal(0, 0.5)
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": treated,
                    "post": post,
                    "outcome": y,
                }
            )
    return pd.DataFrame(rows), meta


GENERATORS = {
    "randomized": generate_randomized,
    "confounded": generate_confounded,
    "did": generate_did,
    "did_violation": generate_did_violation,
}
