"""Binomial GLM (logistic regression) helpers: model fitting, likelihood-ratio tests
and profile-likelihood confidence intervals."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import brentq


def fit_binomial_glm(
    df,
    response,
    variable_group,
    interactions=None,
    reference=None,
    scale=True,
):
    """
    Logistic regression (binomial GLM, logit link) on the complete cases of
    `response` + `variable_group`.

    interactions : list of tuples, e.g. [("age", "sex_v2")]
                   (each variable must also be in variable_group)
    reference    : {categorical_var: reference_level}; default = most frequent level
    scale        : standardise continuous predictors (mean 0, SD 1)

    Returns (model, fitted results, data used).
    """
    interactions = interactions or []
    reference = reference or {}
    d = df[[response] + variable_group].dropna().copy()
    print(
        f"Complete cases: {len(d)} / {len(df)} rows "
        f"({len(df) - len(d)} dropped)\n"
    )
    d["y"] = (d[response] == 1).astype(int)

    # one formula term per variable, reused for main effects AND interactions
    term = {}
    for col in variable_group:
        is_cat = (
            not pd.api.types.is_numeric_dtype(d[col])
            or pd.api.types.is_bool_dtype(d[col])
            or isinstance(d[col].dtype, pd.CategoricalDtype)
        )
        if is_cat:
            ref = reference.get(col, d[col].value_counts().idxmax())
            d[col] = d[col].astype(str)
            term[col] = f"C(Q('{col}'), Treatment('{ref}'))"
        else:
            if scale and d[col].nunique() > 2:  # leave 0/1 variables unscaled
                d[col] = (d[col] - d[col].mean()) / d[col].std()
            term[col] = f"Q('{col}')"

    rhs = [term[c] for c in variable_group]
    for inter in interactions:
        missing = [v for v in inter if v not in term]
        if missing:
            raise ValueError(f"Interaction {inter}: {missing} not in variable_group")
        rhs.append(":".join(term[v] for v in inter))
    formula = "y ~ " + " + ".join(rhs)
    print(formula, "\n")

    model = smf.glm(formula, data=d, family=sm.families.Binomial())
    return model, model.fit(), d


def lr_test(res_full, res_reduced):
    """Likelihood-ratio test between nested models fitted on the same rows."""
    assert res_full.nobs == res_reduced.nobs, "models must be fitted on the same rows"
    lr = 2 * (res_full.llf - res_reduced.llf)
    df = res_full.df_model - res_reduced.df_model
    return lr, df, stats.chi2.sf(lr, df)


def profile_ci(res, name, alpha=0.05):
    """
    Profile-likelihood confidence interval (log-odds scale) for coefficient `name`.

    The interval contains every value b for which the likelihood-ratio test of
    H0: beta = b is not rejected, so it always agrees with the LR p-value (unlike the
    Wald interval, which uses the standard error at the estimate).
    """
    X, y = res.model.exog, res.model.endog
    j = list(res.params.index).index(name)
    X_rest = np.delete(X, j, axis=1)
    crit = stats.chi2.ppf(1 - alpha, 1)

    def lr_minus_crit(b):  # refit with beta_j fixed at b (as an offset)
        r = sm.GLM(y, X_rest, family=sm.families.Binomial(), offset=b * X[:, j]).fit()
        return 2 * (res.llf - r.llf) - crit

    b, se = res.params[name], res.bse[name]
    return brentq(lr_minus_crit, b - 8 * se, b), brentq(lr_minus_crit, b, b + 8 * se)
