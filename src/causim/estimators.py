"""Estimator implementations returning point estimates and labels."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class Estimate:
    name: str
    ate_hat: float
    diagnostics: dict[str, float] = field(default_factory=dict)


def _require_both_treatment_arms(df: pd.DataFrame) -> None:
    if "treatment" not in df.columns:
        raise ValueError("treatment column is required")
    observed = set(df["treatment"].dropna().unique())
    if observed != {0, 1} or df["treatment"].isna().any():
        raise ValueError("treatment must contain both binary arms 0 and 1 with no missing values")


def _require_finite_numeric_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"required estimator columns are missing: {', '.join(missing)}")
    normalized = df.copy()
    for column in columns:
        values = pd.to_numeric(normalized[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain only finite numeric values")
        normalized[column] = values
    return normalized


def naive_ate(df: pd.DataFrame) -> Estimate:
    df = _require_finite_numeric_columns(df, ("outcome",))
    _require_both_treatment_arms(df)
    treated = df.loc[df["treatment"] == 1, "outcome"].mean()
    control = df.loc[df["treatment"] == 0, "outcome"].mean()
    return Estimate("naive_diff_in_means", float(treated - control))


def ols_adjusted(df: pd.DataFrame) -> Estimate:
    df = _require_finite_numeric_columns(df, ("outcome", "confounder"))
    _require_both_treatment_arms(df)
    x = sm.add_constant(
        pd.DataFrame({"treatment": df["treatment"], "confounder": df["confounder"]})
    )
    model = sm.OLS(df["outcome"], x).fit()
    return Estimate("ols_with_confounder", float(model.params["treatment"]))


def ipw_ate(df: pd.DataFrame) -> Estimate:
    df = _require_finite_numeric_columns(df, ("outcome", "confounder"))
    _require_both_treatment_arms(df)
    x = sm.add_constant(df[["confounder"]])
    raw_prop = sm.Logit(df["treatment"], x).fit(disp=0).predict()
    prop = np.clip(raw_prop, 0.05, 0.95)
    w1 = df["treatment"] / prop
    w0 = (1 - df["treatment"]) / (1 - prop)
    y1 = (w1 * df["outcome"]).sum() / w1.sum()
    y0 = (w0 * df["outcome"]).sum() / w0.sum()

    def effective_sample_size(weights: pd.Series) -> float:
        return float(weights.sum() ** 2 / (weights.pow(2).sum()))

    return Estimate(
        "ipw",
        float(y1 - y0),
        {
            "propensity_min": float(raw_prop.min()),
            "propensity_max": float(raw_prop.max()),
            "clipped_fraction": float((raw_prop != prop).mean()),
            "ess_treated": effective_sample_size(w1),
            "ess_control": effective_sample_size(w0),
        },
    )


def did_twfe(df: pd.DataFrame) -> Estimate:
    work = df.copy()
    work["treat_post"] = work["treated"] * work["post"]
    x = sm.add_constant(work[["treated", "post", "treat_post"]])
    model = sm.OLS(work["outcome"], x).fit(cov_type="cluster", cov_kwds={"groups": work["unit"]})
    return Estimate(
        "did_twfe",
        float(model.params["treat_post"]),
        {
            "clustered_se": float(model.bse["treat_post"]),
            "p_value": float(model.pvalues["treat_post"]),
        },
    )


def run_for_scenario(name: str, df: pd.DataFrame) -> list[Estimate]:
    if name == "randomized":
        return [naive_ate(df.rename(columns={"treatment": "treatment"}))]
    if name == "confounded":
        return [naive_ate(df), ols_adjusted(df), ipw_ate(df)]
    if name in ("did", "did_violation"):
        return [did_twfe(df)]
    raise ValueError(f"unknown scenario {name}")
