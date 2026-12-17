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
    diagnostics: dict[str, float | int | bool | str | None] = field(default_factory=dict)


def _p_value_diagnostics(value: float) -> dict[str, float | bool | None]:
    """Do not encode floating-point underflow as an exact zero probability."""
    p_value = float(value)
    underflow = p_value == 0.0
    return {
        "p_value": None if underflow else p_value,
        "p_value_underflow": underflow,
    }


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
    try:
        fitted = sm.Logit(df["treatment"], x).fit(disp=0)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise ValueError(
            "IPW propensity model could not be fit; check treatment separation and covariate variation"
        ) from exc
    if not bool(getattr(fitted, "mle_retvals", {}).get("converged", True)):
        raise ValueError(
            "IPW propensity model did not converge; check treatment separation and covariate variation"
        )
    raw_prop = np.asarray(fitted.predict(), dtype=float)
    if not np.isfinite(raw_prop).all():
        raise ValueError("IPW propensity model returned non-finite scores")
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
    required = {"unit", "period", "treated", "post", "outcome"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"DiD data is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("DiD data must contain at least one row")

    work = _require_finite_numeric_columns(df, ("treated", "post", "outcome"))
    for column in ("treated", "post"):
        if not work[column].isin((0, 1)).all():
            raise ValueError(f"{column} must contain only binary 0/1 values")
    if work["unit"].isna().any() or work["period"].isna().any():
        raise ValueError("unit and period must not contain missing values")
    if work.duplicated(["unit", "period"]).any():
        raise ValueError("DiD panel must contain at most one observation per unit and period")

    treatment_counts = work.groupby("unit", observed=True)["treated"].nunique()
    if (treatment_counts != 1).any():
        raise ValueError("treated status must be constant within each unit")
    if work["treated"].nunique() != 2:
        raise ValueError("DiD data must contain both treated and control units")
    post_counts = work.groupby("unit", observed=True)["post"].nunique()
    if (post_counts != 2).any():
        raise ValueError("each DiD unit must have observations in both pre and post periods")
    period_post_counts = work.groupby("period", observed=True)["post"].nunique()
    if (period_post_counts != 1).any():
        raise ValueError("post status must be consistent within each period")

    work["treat_post"] = work["treated"] * work["post"]
    fixed_effects = pd.get_dummies(
        work[["unit", "period"]].astype("category"), drop_first=True, dtype=float
    )
    x = pd.concat([fixed_effects, work[["treat_post"]]], axis=1)
    x = sm.add_constant(x, has_constant="add")
    model = sm.OLS(work["outcome"], x).fit(
        cov_type="cluster",
        cov_kwds={"groups": work["unit"], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    interval = model.conf_int(alpha=0.05).loc["treat_post"]
    return Estimate(
        "did_twfe",
        float(model.params["treat_post"]),
        {
            "clustered_se": float(model.bse["treat_post"]),
            **_p_value_diagnostics(model.pvalues["treat_post"]),
            "cluster_count": int(work["unit"].nunique()),
            "inference_df": int(model.df_resid_inference),
            "ci95_lower": float(interval.iloc[0]),
            "ci95_upper": float(interval.iloc[1]),
        },
    )


def did_staggered_twfe(df: pd.DataFrame) -> Estimate:
    """Estimate a homogeneous staggered-adoption effect with unit/time fixed effects."""
    required = {"unit", "period", "treatment", "outcome"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"staggered DiD data is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("staggered DiD data must contain at least one row")

    work = _require_finite_numeric_columns(df, ("treatment", "period", "outcome"))
    if not work["treatment"].isin((0, 1)).all():
        raise ValueError("treatment must contain only binary 0/1 values")
    if work["unit"].isna().any() or work["period"].isna().any():
        raise ValueError("unit and period must not contain missing values")
    if work.duplicated(["unit", "period"]).any():
        raise ValueError(
            "staggered DiD panel must contain at most one observation per unit and period"
        )
    treatment_counts = work.groupby("unit", observed=True)["treatment"].nunique()
    for _, unit_rows in work.groupby("unit", observed=True, sort=False):
        ordered_treatment = unit_rows.sort_values("period")["treatment"]
        if ordered_treatment.diff().lt(0).any():
            raise ValueError("staggered treatment must remain on after adoption")
    if (treatment_counts > 1).sum() == 0:
        raise ValueError("staggered DiD data must include treatment adoption over time")
    if work["treatment"].nunique() != 2:
        raise ValueError("staggered DiD data must contain treated and untreated observations")

    fixed_effects = pd.get_dummies(
        work[["unit", "period"]].astype("category"), drop_first=True, dtype=float
    )
    x = sm.add_constant(pd.concat([fixed_effects, work[["treatment"]]], axis=1), has_constant="add")
    model = sm.OLS(work["outcome"], x).fit(
        cov_type="cluster",
        cov_kwds={"groups": work["unit"], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    interval = model.conf_int(alpha=0.05).loc["treatment"]
    return Estimate(
        "staggered_twfe",
        float(model.params["treatment"]),
        {
            "clustered_se": float(model.bse["treatment"]),
            **_p_value_diagnostics(model.pvalues["treatment"]),
            "cluster_count": int(work["unit"].nunique()),
            "inference_df": int(model.df_resid_inference),
            "ci95_lower": float(interval.iloc[0]),
            "ci95_upper": float(interval.iloc[1]),
        },
    )


def run_for_scenario(name: str, df: pd.DataFrame) -> list[Estimate]:
    if name == "randomized":
        return [naive_ate(df.rename(columns={"treatment": "treatment"}))]
    if name == "confounded":
        return [naive_ate(df), ols_adjusted(df), ipw_ate(df)]
    if name in ("did", "did_violation"):
        return [did_twfe(df)]
    if name == "staggered":
        return [did_staggered_twfe(df)]
    raise ValueError(f"unknown scenario {name}")
