# Clustered interval calibration

## Protocol

This diagnostic runs 200 independent seeds from each fixed synthetic data-generating process,
starting at seed 3100. It checks the empirical coverage of the reported 95% unit-clustered t
interval for parallel-trends DiD, a deliberate differential-trend violation, and homogeneous
staggered adoption.

| Scenario | Mean estimate | Bias | 95% CI coverage | Wilson 95% interval for coverage | Mean interval width |
|---|---:|---:|---:|---:|---:|
| Parallel-trends DiD | 2.9983 | -0.0017 | 97.5% | 94.3%–98.9% | 0.1878 |
| Differential-trend violation | 3.4478 | 0.4478 | 0.0% | 0.0%–1.9% | 0.1759 |
| Homogeneous staggered adoption | 1.9962 | -0.0038 | 97.0% | 93.6%–98.6% | 0.1529 |

The violation scenario has a true effect of 3.0. Its estimator is biased upward by 0.4478 and
none of the 200 reported intervals contain the true effect. The Wilson upper bound shows that
zero observed coverage is compatible with a small positive coverage rate. It is not evidence
that the rate is exactly zero.

## Reproduce

Requires the project development dependencies. Run from the repository root.

```python
import json
from pathlib import Path

from causim.cli import run_monte_carlo

scenarios = {
    name: run_monte_carlo(name, repetitions=200, seed=3100)
    for name in ("did", "did_violation", "staggered")
}
Path("results/clustered_interval_coverage_seed3100_r200.json").write_text(
    json.dumps({
        "study": "clustered-did-interval-coverage",
        "seed_start": 3100,
        "repetitions_per_scenario": 200,
        "scenarios": scenarios,
        "limitations": [
            "Synthetic data with fixed data-generating processes.",
            "Coverage rates are Monte Carlo estimates with Wilson score intervals.",
            "Results do not establish validity for other populations, designs, or treatment-effect patterns.",
        ],
    }, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
```

The full machine-readable output is in
[`results/clustered_interval_coverage_seed3100_r200.json`](results/clustered_interval_coverage_seed3100_r200.json).

## Limits

These are results for the project’s synthetic designs and fixed parameters. The parallel-trends
case and staggered case meet the assumptions built into their generators. The violation case
deliberately breaks parallel trends. The results do not establish inference validity for other
designs, populations, numbers of clusters, treatment-effect patterns, or dependence structures.
Coverage is estimated with 200 replications, so its Wilson interval is still fairly wide.
