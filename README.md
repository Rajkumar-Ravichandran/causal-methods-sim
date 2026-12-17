# causal-methods-sim

Synthetic worlds with **known average treatment effects**. Compare estimators when assumptions hold or break.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make demo
make check
```

Run independent seeds to measure estimator performance across replications:

```bash
causim confounded --seed 10 --repetitions 200 --json
```

The Monte Carlo summary reports mean estimate, empirical bias, RMSE, estimate standard deviation,
and Monte Carlo standard error of the mean. For clustered DiD intervals, it also reports empirical
coverage, the binomial Monte Carlo standard error, and a 95% Wilson interval for the coverage rate.
This interval shows simulation uncertainty when the observed rate is zero or one. A single-seed run
remains the default.
For estimators that report unit-clustered standard errors, inference uses a t reference with
degrees of freedom based on the number of independent units. Repeated runs report empirical
coverage and mean width for those 95% confidence intervals. Coverage is a simulation diagnostic,
not a guarantee that the interval is valid under every data-generating process.

## What decision this enables

You choose an estimator **after** you name the violated assumption, not after you pick the smallest p-value.

## Failure mode

_IPW with extreme propensity scores_ blows up variance. This demo clips propensities to `[0.05, 0.95]` and reports the raw propensity range, clipped fraction, and treated/control effective sample sizes. Production analysis still needs overlap review.

The two-way fixed-effects DiD reports standard errors clustered by unit to account for repeated observations within each unit. The `staggered` scenario simulates two adoption cohorts and never-treated controls, with a homogeneous effect, no anticipation, and parallel untreated trends. It uses a separate unit and period fixed-effects estimator with unit-clustered inference. This design does not claim conventional TWFE is valid with heterogeneous effects or already-treated comparisons.

Very small p-values are not rounded to zero. If the numeric result underflows, the report uses `null` for `p_value` and sets `p_value_underflow` to `true`; this does not mean the probability is exactly zero.

## Critic FAQ

**Skeptic:** “This is toy data.”  
**Response:** The point is **signed bias direction** when parallel trends or ignorability fail, not realistic effect sizes.

See [CASE_STUDY.md](CASE_STUDY.md) and [PLAN.md](PLAN.md).
See [CALIBRATION.md](CALIBRATION.md) for a 200-seed coverage study with Wilson intervals and a reproducible JSON artifact.

MIT License.
