"""Estimator implementations returning point estimates and labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class Estimate:
    name: str
    ate_hat: float


def naive_ate(df: pd.DataFrame) -> Estimate:
    treated = df.loc[df["treatment"] == 1, "outcome"].mean()
    control = df.loc[df["treatment"] == 0, "outcome"].mean()
    return Estimate("naive_diff_in_means", float(treated - control))


def ols_adjusted(df: pd.DataFrame) -> Estimate:
    x = sm.add_constant(
        pd.DataFrame({"treatment": df["treatment"], "confounder": df["confounder"]})
    )
    model = sm.OLS(df["outcome"], x).fit()
    return Estimate("ols_with_confounder", float(model.params["treatment"]))


def ipw_ate(df: pd.DataFrame) -> Estimate:
    x = sm.add_constant(df[["confounder"]])
    prop = sm.Logit(df["treatment"], x).fit(disp=0).predict()
    prop = np.clip(prop, 0.05, 0.95)
    w1 = df["treatment"] / prop
    w0 = (1 - df["treatment"]) / (1 - prop)
    y1 = (w1 * df["outcome"]).sum() / w1.sum()
    y0 = (w0 * df["outcome"]).sum() / w0.sum()
    return Estimate("ipw", float(y1 - y0))


def did_twfe(df: pd.DataFrame) -> Estimate:
    work = df.copy()
    work["treat_post"] = work["treated"] * work["post"]
    x = sm.add_constant(work[["treated", "post", "treat_post"]])
    model = sm.OLS(work["outcome"], x).fit()
    return Estimate("did_twfe", float(model.params["treat_post"]))


def run_for_scenario(name: str, df: pd.DataFrame) -> list[Estimate]:
    if name == "randomized":
        return [naive_ate(df.rename(columns={"treatment": "treatment"}))]
    if name == "confounded":
        return [naive_ate(df), ols_adjusted(df), ipw_ate(df)]
    if name in ("did", "did_violation"):
        return [did_twfe(df)]
    raise ValueError(f"unknown scenario {name}")
