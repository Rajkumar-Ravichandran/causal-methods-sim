import pytest

from causim.cli import run_scenario
from causim.dgp import (
    generate_confounded,
    generate_did,
    generate_did_violation,
    generate_randomized,
)
from causim.estimators import ipw_ate, naive_ate, ols_adjusted


@pytest.mark.parametrize(
    "scenario,estimator,max_abs_bias",
    [
        ("randomized", "naive_diff_in_means", 0.15),
        ("confounded", "ols_with_confounder", 0.2),
        ("confounded", "ipw", 0.25),
        ("did", "did_twfe", 0.35),
    ],
)
def test_estimator_near_truth(scenario: str, estimator: str, max_abs_bias: float) -> None:
    out = run_scenario(scenario, seed=42)
    row = next(e for e in out["estimates"] if e["estimator"] == estimator)
    assert abs(row["bias"]) < max_abs_bias


def test_naive_biased_under_confounding() -> None:
    out = run_scenario("confounded", seed=7)
    naive = next(e for e in out["estimates"] if e["estimator"] == "naive_diff_in_means")
    assert abs(naive["bias"]) > 0.5


def test_ipw_reports_overlap_and_weight_concentration() -> None:
    out = run_scenario("confounded", seed=42)
    ipw = next(row for row in out["estimates"] if row["estimator"] == "ipw")

    assert 0 <= ipw["propensity_min"] <= ipw["propensity_max"] <= 1
    assert 0 <= ipw["clipped_fraction"] <= 1
    assert 0 < ipw["ess_treated"] <= out["n_rows"]
    assert 0 < ipw["ess_control"] <= out["n_rows"]


def test_did_violation_increases_bias() -> None:
    ok = run_scenario("did", seed=1)
    bad = run_scenario("did_violation", seed=1)
    ok_bias = abs(ok["estimates"][0]["bias"])
    bad_bias = abs(bad["estimates"][0]["bias"])
    assert bad_bias > ok_bias + 0.3


def test_did_reports_unit_clustered_inference() -> None:
    out = run_scenario("did", seed=42)
    estimate = out["estimates"][0]

    assert estimate["clustered_se"] > 0
    assert 0 <= estimate["p_value"] <= 1


def test_run_scenario_returns_reproducible_cli_contract() -> None:
    first = run_scenario("randomized", seed=11)
    second = run_scenario("randomized", seed=11)

    assert first == second
    assert first["scenario"] == "randomized"
    assert first["n_rows"] == 5000
    assert {"estimator", "ate_hat", "true_ate", "bias"} <= set(first["estimates"][0])


def test_unknown_scenario_fails_with_available_choices() -> None:
    with pytest.raises(SystemExit, match="unknown scenario: missing"):
        run_scenario("missing")


@pytest.mark.parametrize("estimator", [naive_ate, ols_adjusted, ipw_ate])
@pytest.mark.parametrize("treatment", [[1, 1, 1], [0, 0, 0], [0, 1, None], [0, 1, 2]])
def test_estimators_reject_missing_or_invalid_treatment_arms(estimator, treatment) -> None:
    import pandas as pd

    df = pd.DataFrame(
        {"treatment": treatment, "confounder": [0.1, -0.2, 0.3], "outcome": [1, 2, 3]}
    )

    with pytest.raises(ValueError, match="both binary arms 0 and 1"):
        estimator(df)


@pytest.mark.parametrize(
    "estimator,column,value",
    [
        (naive_ate, "outcome", float("nan")),
        (ols_adjusted, "confounder", float("inf")),
        (ipw_ate, "outcome", "not numeric"),
    ],
)
def test_estimators_reject_nonfinite_or_nonnumeric_data(estimator, column, value) -> None:
    import pandas as pd

    df = pd.DataFrame(
        {"treatment": [0, 1, 0, 1], "confounder": [0.1, 0.2, -0.1, -0.2], "outcome": [1, 2, 3, 4]}
    )
    df[column] = df[column].astype(object)
    df.loc[0, column] = value

    with pytest.raises(ValueError, match=f"{column} must contain only finite numeric values"):
        estimator(df)


@pytest.mark.parametrize("generator", [generate_randomized, generate_confounded])
def test_individual_generators_reject_nonpositive_sample_sizes(generator) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        generator(n=0)


@pytest.mark.parametrize("generator", [generate_did, generate_did_violation])
@pytest.mark.parametrize(
    "kwargs, message", [({"n_units": 1}, "n_units"), ({"n_periods": 1}, "n_periods")]
)
def test_did_generators_require_treatment_and_time_contrasts(generator, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        generator(**kwargs)
