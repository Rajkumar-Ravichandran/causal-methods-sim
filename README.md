# causal-methods-sim

Synthetic worlds with **known average treatment effects**. Compare estimators when assumptions hold or break.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make demo
make check
```

## What decision this enables

You choose an estimator **after** you name the violated assumption, not after you pick the smallest p-value.

## Failure mode

_IPW with extreme propensity scores_ blows up variance. This demo clips propensities to `[0.05, 0.95]`. Production code needs overlap diagnostics.

## Critic FAQ

**Skeptic:** “This is toy data.”  
**Response:** The point is **signed bias direction** when parallel trends or ignorability fail, not realistic effect sizes.

See [CASE_STUDY.md](CASE_STUDY.md) and [PLAN.md](PLAN.md).

MIT License.