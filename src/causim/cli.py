"""CLI entry point."""

from __future__ import annotations

import argparse
import json

import numpy as np

from causim.dgp import GENERATORS
from causim.estimators import run_for_scenario


def _wilson_interval(
    successes: int, total: int, z_score: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a Wilson score interval for a binomial proportion."""
    if total < 1 or successes < 0 or successes > total:
        raise ValueError("successes and total must define a non-empty binomial sample")
    proportion = successes / total
    z_squared = z_score**2
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    half_width = (
        z_score
        * np.sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total**2))
        / denominator
    )
    lower = 0.0 if successes == 0 else max(0.0, float(center - half_width))
    upper = 1.0 if successes == total else min(1.0, float(center + half_width))
    return lower, upper


def run_scenario(name: str, seed: int = 0) -> dict:
    if name not in GENERATORS:
        raise SystemExit(f"unknown scenario: {name}; choose from {sorted(GENERATORS)}")
    df, meta = GENERATORS[name](seed=seed)
    estimates = run_for_scenario(name, df)
    rows = []
    for est in estimates:
        bias = est.ate_hat - meta.true_ate
        rows.append(
            {
                "estimator": est.name,
                "ate_hat": round(est.ate_hat, 4),
                "true_ate": meta.true_ate,
                "bias": round(bias, 4),
                **{
                    key: value
                    if key in {"p_value", "p_value_underflow"}
                    or isinstance(value, (str, bool, int))
                    or value is None
                    else round(value, 4)
                    for key, value in est.diagnostics.items()
                },
            }
        )
    return {
        "scenario": meta.name,
        "assumption_note": meta.assumption_note,
        "n_rows": len(df),
        "estimates": rows,
    }


def run_monte_carlo(name: str, repetitions: int = 100, seed: int = 0) -> dict:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("repetitions must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if name not in GENERATORS:
        raise SystemExit(f"unknown scenario: {name}; choose from {sorted(GENERATORS)}")
    runs = []
    for offset in range(repetitions):
        frame, meta = GENERATORS[name](seed=seed + offset)
        runs.append((frame, meta, run_for_scenario(name, frame)))
    true_ate = runs[0][1].true_ate
    summaries = []
    estimator_names = [estimate.name for estimate in runs[0][2]]
    for estimator in estimator_names:
        estimator_runs = [
            next(result for result in run_estimates if result.name == estimator)
            for _, _, run_estimates in runs
        ]
        estimates = np.array([result.ate_hat for result in estimator_runs], dtype=float)
        errors = estimates - true_ate
        summary = {
            "estimator": estimator,
            "true_ate": true_ate,
            "mean_estimate": float(np.mean(estimates)),
            "empirical_bias": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "estimate_sd": float(np.std(estimates, ddof=1)),
            "mc_se_mean": float(np.std(estimates, ddof=1) / np.sqrt(repetitions)),
        }
        if all("clustered_se" in result.diagnostics for result in estimator_runs):
            lower = np.array([result.diagnostics["ci95_lower"] for result in estimator_runs])
            upper = np.array([result.diagnostics["ci95_upper"] for result in estimator_runs])
            covered = (lower <= true_ate) & (true_ate <= upper)
            coverage = float(np.mean(covered))
            coverage_interval = _wilson_interval(int(np.sum(covered)), repetitions)
            summary.update(
                {
                    "cluster_t_95_ci_coverage": coverage,
                    "cluster_t_95_ci_coverage_mcse": float(
                        np.sqrt(coverage * (1 - coverage) / repetitions)
                    ),
                    "cluster_t_95_ci_coverage_wilson_95_lower": coverage_interval[0],
                    "cluster_t_95_ci_coverage_wilson_95_upper": coverage_interval[1],
                    "cluster_t_95_ci_mean_width": float(np.mean(upper - lower)),
                    "cluster_count": int(estimator_runs[0].diagnostics["cluster_count"]),
                    "inference_df": int(estimator_runs[0].diagnostics["inference_df"]),
                }
            )
        summaries.append(summary)
    return {
        "scenario": runs[0][1].name,
        "assumption_note": runs[0][1].assumption_note,
        "seed_start": seed,
        "repetitions": repetitions,
        "n_rows_per_replication": len(runs[0][0]),
        "estimates": summaries,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run causal method scenarios.")
    parser.add_argument(
        "scenario",
        nargs="?",
        default="all",
        help="scenario name or 'all'",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--repetitions", type=int, default=1, help="independent seeds for a Monte Carlo summary"
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    names = sorted(GENERATORS) if args.scenario == "all" else [args.scenario]
    if args.repetitions < 1:
        parser.error("--repetitions must be a positive integer")
    if args.repetitions == 1:
        results = [run_scenario(n, seed=args.seed) for n in names]
    else:
        results = [run_monte_carlo(n, repetitions=args.repetitions, seed=args.seed) for n in names]
    if args.as_json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
        return
    for r in results:
        print(f"\n== {r['scenario']} ==")
        print(r["assumption_note"])
        for row in r["estimates"]:
            if "ate_hat" in row:
                print(
                    f"  {row['estimator']}: hat={row['ate_hat']} "
                    f"true={row['true_ate']} bias={row['bias']}"
                )
            else:
                print(
                    f"  {row['estimator']}: mean={row['mean_estimate']:.4f} "
                    f"bias={row['empirical_bias']:.4f} rmse={row['rmse']:.4f} "
                    f"sd={row['estimate_sd']:.4f}"
                )
            diagnostics = {
                key: value
                for key, value in row.items()
                if key.startswith(("propensity_", "clipped_", "ess_"))
            }
            if diagnostics:
                print(f"    IPW diagnostics: {diagnostics}")
            interval_metrics = {
                key: value for key, value in row.items() if key.startswith("cluster_t_95_ci_")
            }
            if interval_metrics:
                print(f"    Cluster t-reference 95% CI metrics: {interval_metrics}")
            inference = {
                key: value
                for key, value in row.items()
                if key
                in {
                    "clustered_se",
                    "p_value",
                    "p_value_underflow",
                    "cluster_count",
                    "inference_df",
                    "ci95_lower",
                    "ci95_upper",
                }
            }
            if inference:
                print(f"    Clustered t-reference inference: {inference}")


if __name__ == "__main__":
    main()
