import pytest

from causim.cli import run_scenario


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


def test_did_violation_increases_bias() -> None:
    ok = run_scenario("did", seed=1)
    bad = run_scenario("did_violation", seed=1)
    ok_bias = abs(ok["estimates"][0]["bias"])
    bad_bias = abs(bad["estimates"][0]["bias"])
    assert bad_bias > ok_bias + 0.3
