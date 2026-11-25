# Case study — confounded treatment

**Question:** Should we trust a simple treated vs control contrast?

**Ground truth:** ATE = 1.5 (simulator `confounded`, seed 7).

| Estimator | ATE hat | Bias |
|-----------|---------|------|
| Naive | ~2.5+ | > 0.5 (wrong) |
| OLS + confounder | ~1.5 | < 0.2 |
| IPW | ~1.5 | < 0.25 |

**Decision:** Block launch of a “treatment winner” narrative until adjustment or design fixes ignorability.

**Skeptic attack:** OLS needs correct functional form.  
**Response:** Simulator uses linear DGP; next wave adds misspecified OLS scenario in PLAN.md.