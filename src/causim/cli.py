"""CLI entry point."""

from __future__ import annotations

import argparse
import json

from causim.dgp import GENERATORS
from causim.estimators import run_for_scenario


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
                **{key: round(value, 4) for key, value in est.diagnostics.items()},
            }
        )
    return {
        "scenario": meta.name,
        "assumption_note": meta.assumption_note,
        "n_rows": len(df),
        "estimates": rows,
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
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    names = sorted(GENERATORS) if args.scenario == "all" else [args.scenario]
    results = [run_scenario(n, seed=args.seed) for n in names]
    if args.as_json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
        return
    for r in results:
        print(f"\n== {r['scenario']} ==")
        print(r["assumption_note"])
        for row in r["estimates"]:
            print(
                f"  {row['estimator']}: hat={row['ate_hat']} true={row['true_ate']} bias={row['bias']}"
            )
            diagnostics = {
                key: value
                for key, value in row.items()
                if key.startswith(("propensity_", "clipped_", "ess_"))
            }
            if diagnostics:
                print(f"    IPW diagnostics: {diagnostics}")
            inference = {
                key: value for key, value in row.items() if key in {"clustered_se", "p_value"}
            }
            if inference:
                print(f"    Clustered inference: {inference}")


if __name__ == "__main__":
    main()
