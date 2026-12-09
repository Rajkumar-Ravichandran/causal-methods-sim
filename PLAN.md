# Causal Methods Simulator — Implementation Plan

> **For agentic workers:** Execute task-by-task; Opus reviews scope; Composer 2.5 implements; Composer runs
> `docs/CODE_REVIEW.md` from `ds-breadth-portfolio`.

**Goal:** A reproducible simulator where ground-truth ATE is known; compare naive and principled estimators and document bias when assumptions break.

**Architecture:** Python package `causim` with pluggable DGPs (`dgp/`) and estimators (`estimators/`). CLI `causim run <scenario>` prints JSON + human table. Pytest fixes seeds and asserts error bounds.

**Tech Stack:** Python 3.11+, numpy, pandas, statsmodels, pytest, ruff.

## Global Constraints

- No real company data; all synthetic.
- Every scenario documents violated assumption in output.
- MIT license; `make check` = ruff + pytest.

---

## Task 1 — Scaffold (wave 1)

- [x] `pyproject.toml`, `src/causim/`, `tests/`, `Makefile`
- [x] Base `Scenario` dataclass: name, true_ate, n, seed

## Task 2 — DGPs

- [x] `randomized` — ATE identifiable by design
- [x] `confounded` — naive bias, OLS/IPW recover (approx)
- [x] `did` — parallel trends holds
- [x] `did_violation` — trends diverge; DiD biased

## Task 3 — Estimators

- [x] Naive difference in means
- [x] OLS with confounders
- [x] IPW (stabilized, simple)
- [x] Two-way DiD (OLS interaction)

## Task 4 — CLI + docs

- [x] `causim run --scenario all`
- [x] `CASE_STUDY.md`, README with critic FAQ
- [x] Wave 1.1: add homogeneous staggered adoption with never-treated controls and clustered TWFE inference

## Task 5 — CI

- [x] GitHub Actions workflow template in `.github/workflows/ci.yml`
