import pytest

from causim.cli import _wilson_interval, main, run_monte_carlo, run_scenario
from causim.dgp import (
    generate_confounded,
    generate_did,
    generate_did_violation,
    generate_randomized,
    generate_staggered,
)
from causim.estimators import did_staggered_twfe, did_twfe, ipw_ate, naive_ate, ols_adjusted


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


def test_ipw_reports_actionable_error_when_propensity_model_is_separated() -> None:
    import pandas as pd
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

    df = pd.DataFrame(
        {
            "treatment": [0, 0, 0, 1, 1, 1],
            "confounder": [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
            "outcome": [0.1, 0.3, -0.2, 1.1, 0.9, 1.4],
        }
    )

    with (
        pytest.warns((ConvergenceWarning, PerfectSeparationWarning)),
        pytest.raises(ValueError, match="IPW propensity model did not converge"),
    ):
        ipw_ate(df)


def test_ipw_rejects_nonfinite_predicted_propensities(monkeypatch) -> None:
    import pandas as pd

    class FakeLogit:
        def __init__(self, *_args, **_kwargs):
            pass

        def fit(self, **_kwargs):
            class Result:
                def __init__(self):
                    self.mle_retvals = {"converged": True}

                def predict(self):
                    return [0.2, float("nan"), 0.8, 0.9]

            return Result()

    monkeypatch.setattr("causim.estimators.sm.Logit", FakeLogit)
    df = pd.DataFrame(
        {
            "treatment": [0, 1, 0, 1],
            "confounder": [-1.0, 1.0, -0.5, 0.5],
            "outcome": [0.1, 0.9, -0.2, 1.1],
        }
    )

    with pytest.raises(ValueError, match="non-finite scores"):
        ipw_ate(df)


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
    assert estimate["p_value"] is None or 0 < estimate["p_value"] <= 1
    assert estimate["p_value_underflow"] is (estimate["p_value"] is None)
    assert estimate["cluster_count"] == 400
    assert estimate["inference_df"] == 399
    assert estimate["ci95_lower"] < estimate["ate_hat"] < estimate["ci95_upper"]


def test_staggered_adoption_recovers_effect_with_clustered_inference() -> None:
    result = run_scenario("staggered", seed=42)
    estimate = result["estimates"][0]

    assert estimate["estimator"] == "staggered_twfe"
    assert abs(estimate["bias"]) < 0.35
    assert estimate["clustered_se"] > 0
    assert estimate["p_value"] is None or 0 < estimate["p_value"] <= 1
    assert estimate["p_value_underflow"] is (estimate["p_value"] is None)
    assert "different periods across cohorts" in result["assumption_note"]


def test_did_uses_cluster_count_for_small_sample_t_inference() -> None:
    import pandas as pd

    rows = []
    for unit in range(12):
        treated = int(unit < 6)
        for period in (0, 1):
            post = int(period == 1)
            noise = ((unit % 3) - 1) * 0.25 if post else 0.0
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": treated,
                    "post": post,
                    "outcome": 0.1 * unit + 0.4 * post + treated * post + noise,
                }
            )

    estimate = did_twfe(pd.DataFrame(rows))
    interval_width = estimate.diagnostics["ci95_upper"] - estimate.diagnostics["ci95_lower"]

    assert estimate.diagnostics["cluster_count"] == 12
    assert estimate.diagnostics["inference_df"] == 11
    assert interval_width > 2 * 1.96 * estimate.diagnostics["clustered_se"]


def test_run_scenario_preserves_small_nonzero_p_value(monkeypatch) -> None:
    from causim.cli import run_scenario
    from causim.estimators import Estimate

    monkeypatch.setattr(
        "causim.cli.run_for_scenario",
        lambda _name, _data: [
            Estimate(
                "did_twfe",
                2.0,
                {"clustered_se": 0.2, "p_value": 0.00001234, "p_value_underflow": False},
            )
        ],
    )

    estimate = run_scenario("did", seed=42)["estimates"][0]

    assert estimate["p_value"] == 0.00001234
    assert estimate["p_value_underflow"] is False


def test_staggered_estimator_rejects_static_treatment() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "unit": ["a", "a", "b", "b"],
            "period": [0, 1, 0, 1],
            "treatment": [0, 0, 1, 1],
            "outcome": [1.0, 2.0, 3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match="treatment adoption over time"):
        did_staggered_twfe(df)


def test_staggered_estimator_rejects_treatment_reversal() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "unit": ["adopter"] * 3 + ["control"] * 3,
            "period": [0, 1, 2, 0, 1, 2],
            "treatment": [0, 1, 0, 0, 0, 0],
            "outcome": [1.0, 2.0, 3.0, 0.5, 1.5, 2.5],
        }
    )

    with pytest.raises(ValueError, match="must remain on after adoption"):
        did_staggered_twfe(df)


def test_staggered_generator_rejects_too_few_periods() -> None:
    with pytest.raises(ValueError, match="at least 4 periods"):
        generate_staggered(n_units=10, n_periods=3)

    with pytest.raises(ValueError, match="at least 4 units"):
        generate_staggered(n_units=3, n_periods=8)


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


def test_monte_carlo_summary_is_reproducible_and_reports_error_metrics() -> None:
    first = run_monte_carlo("randomized", repetitions=4, seed=11)
    second = run_monte_carlo("randomized", repetitions=4, seed=11)

    assert first == second
    assert first["repetitions"] == 4
    assert first["seed_start"] == 11
    row = first["estimates"][0]
    assert row["estimator"] == "naive_diff_in_means"
    assert row["rmse"] >= abs(row["empirical_bias"])
    assert row["estimate_sd"] > 0
    assert row["mc_se_mean"] == pytest.approx(row["estimate_sd"] / 2)


@pytest.mark.parametrize("scenario", ["did", "staggered"])
def test_monte_carlo_reports_clustered_interval_calibration(scenario: str) -> None:
    result = run_monte_carlo(scenario, repetitions=4, seed=11)
    row = result["estimates"][0]

    assert 0 <= row["cluster_t_95_ci_coverage"] <= 1
    assert row["cluster_t_95_ci_coverage_mcse"] >= 0
    assert 0 <= row["cluster_t_95_ci_coverage_wilson_95_lower"] <= row["cluster_t_95_ci_coverage"]
    assert row["cluster_t_95_ci_coverage"] <= row["cluster_t_95_ci_coverage_wilson_95_upper"] <= 1
    assert row["cluster_t_95_ci_mean_width"] > 0
    assert row["cluster_count"] == 400
    assert row["inference_df"] == 399


def test_wilson_coverage_interval_remains_informative_at_zero_and_full_coverage() -> None:
    zero_lower, zero_upper = _wilson_interval(0, 200)
    full_lower, full_upper = _wilson_interval(200, 200)

    assert zero_lower == 0
    assert zero_upper == pytest.approx(0.018845, abs=1e-6)
    assert full_lower == pytest.approx(0.981155, abs=1e-6)
    assert full_upper == 1


@pytest.mark.parametrize("successes,total", [(-1, 5), (6, 5), (0, 0)])
def test_wilson_coverage_interval_rejects_invalid_counts(successes: int, total: int) -> None:
    with pytest.raises(ValueError, match="non-empty binomial sample"):
        _wilson_interval(successes, total)


def test_monte_carlo_omits_interval_calibration_without_standard_errors() -> None:
    result = run_monte_carlo("randomized", repetitions=4, seed=11)

    assert not any(key.startswith("cluster_t_95_ci_") for key in result["estimates"][0])


@pytest.mark.parametrize("repetitions", [0, 1, 1.5, True])
def test_monte_carlo_rejects_invalid_repetition_count(repetitions) -> None:
    with pytest.raises(ValueError, match="repetitions must be an integer of at least 2"):
        run_monte_carlo("randomized", repetitions=repetitions)


def test_cli_displays_monte_carlo_summary(capsys) -> None:
    main(["randomized", "--seed", "5", "--repetitions", "3", "--json"])

    import json

    output = json.loads(capsys.readouterr().out)
    assert output["repetitions"] == 3
    assert output["estimates"][0]["rmse"] > 0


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


def test_did_twfe_recovers_effect_with_unit_and_period_fixed_effects() -> None:
    import pandas as pd

    unit_effects = {"u1": -3.0, "u2": 1.5, "u3": 5.0, "u4": 2.0}
    period_effects = {0: -2.0, 1: 0.5, 2: 3.0, 3: -1.0}
    rows = []
    for unit_index, (unit, unit_effect) in enumerate(unit_effects.items()):
        treated = int(unit_index < 2)
        for period, period_effect in period_effects.items():
            post = int(period >= 2)
            rows.append(
                {
                    "unit": unit,
                    "period": period,
                    "treated": treated,
                    "post": post,
                    "outcome": unit_effect + period_effect + 4.0 * treated * post,
                }
            )

    estimate = did_twfe(pd.DataFrame(rows))

    assert estimate.ate_hat == pytest.approx(4.0)


def test_did_twfe_rejects_treatment_changes_within_unit() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "unit": ["a", "a", "b", "b"],
            "period": [0, 1, 0, 1],
            "treated": [0, 1, 1, 1],
            "post": [0, 1, 0, 1],
            "outcome": [1.0, 2.0, 3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match="treated status must be constant"):
        did_twfe(df)


def test_did_twfe_rejects_duplicate_unit_period_rows() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "unit": ["a", "a", "b", "b", "a"],
            "period": [0, 1, 0, 1, 1],
            "treated": [1, 1, 0, 0, 1],
            "post": [0, 1, 0, 1, 1],
            "outcome": [1.0, 2.0, 3.0, 4.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="at most one observation"):
        did_twfe(df)


def test_did_twfe_rejects_inconsistent_pre_post_status_within_period() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "unit": ["treated", "treated", "control", "control"],
            "period": [0, 1, 0, 1],
            "treated": [1, 1, 0, 0],
            "post": [0, 1, 1, 0],
            "outcome": [1.0, 2.0, 3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match="post status must be consistent within each period"):
        did_twfe(df)


@pytest.mark.parametrize(
    "generator",
    [generate_randomized, generate_confounded, generate_did, generate_did_violation],
)
@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_scenario_generators_reject_invalid_seeds(generator, seed) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        generator(seed=seed)
