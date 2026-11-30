"""Univariable association tests between categorical predictors and a binary response:
chi-squared test, Fisher's exact test (2x2) or permutation test when expected counts
are small, Cochran-Armitage trend test for ordered variables, odds ratios vs. a
reference level, and Holm correction across variables."""

import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def create_chi2_table(df, response_var, predictor_var, order=None):
    """Contingency table: rows = predictor levels, columns = response (0, 1)."""
    d = df[[response_var, predictor_var]].dropna()
    tab = pd.crosstab(d[predictor_var].astype(str), d[response_var])
    tab = tab.reindex(columns=[0, 1], fill_value=0)
    if order is not None:                         # put levels in a meaningful order
        tab = tab.reindex([str(o) for o in order if str(o) in tab.index])
    return tab


def permutation_chi2_p(tab, n_perm=10_000, seed=0):
    """Monte-Carlo p-value for the chi2 statistic (Fisher's exact test only exists for 2x2 in scipy)."""
    rng = np.random.default_rng(seed)
    x = np.repeat(np.arange(tab.shape[0]), tab.sum(axis=1).values)
    y = np.concatenate([np.repeat([0, 1], tab.iloc[i].values) for i in range(tab.shape[0])])
    def stat(xx, yy):
        t = np.zeros(tab.shape)
        np.add.at(t, (xx, yy), 1)
        return stats.chi2_contingency(t, correction=False)[0]
    obs = stat(x, y)
    null = np.array([stat(x, rng.permutation(y)) for _ in range(n_perm)])
    return (1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1)


def trend_test(tab):
    """Cochran-Armitage test for a trend in the proportion of events across ORDERED levels
    (scores 0, 1, 2, ...). More powerful than chi2 for never/rarely/occasionally/often."""
    s = np.arange(tab.shape[0], dtype=float)
    n_i, x_i = tab.sum(axis=1).values, tab[1].values
    N, X = n_i.sum(), x_i.sum()
    p = X / N
    T = np.sum(s * (x_i - n_i * p))
    var = p * (1 - p) * (np.sum(n_i * s**2) - np.sum(n_i * s)**2 / N)
    z = T / np.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))


def odds_ratios_vs_reference(tab, reference=None, alpha=0.05):
    """OR of each level vs the reference level, Woolf 95% CI.
    Adds 0.5 to the 4 cells of a comparison that contains a 0 (Haldane-Anscombe)."""
    ref = reference if reference is not None else tab.sum(axis=1).idxmax()   # most frequent
    z = stats.norm.ppf(1 - alpha / 2)
    c, d = tab.loc[ref, 0], tab.loc[ref, 1]
    rows = []
    for lvl in tab.index:
        if lvl == ref:
            continue
        a, b = tab.loc[lvl, 1], tab.loc[lvl, 0]
        cells = np.array([a, b, c, d], float)
        corrected = bool((cells == 0).any())
        if corrected:
            cells += 0.5
        a1, b1, c1, d1 = cells
        log_or = np.log(a1 * c1 / (b1 * d1))
        se = np.sqrt((1 / cells).sum())
        rows.append({"level": lvl, "vs": ref, "infected": int(a), "n": int(a + b),
                     "OR": np.exp(log_or), "CI_lo": np.exp(log_or - z * se),
                     "CI_hi": np.exp(log_or + z * se), "zero_cell_corrected": corrected})
    return pd.DataFrame(rows).set_index("level")


def compute_tests(tab, ordered=False, n_perm=10_000):
    chi2, p, dof, expected = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum()
    V = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    approx_ok = expected.min() >= 1 and (expected < 5).mean() <= 0.2
    if tab.shape == (2, 2):
        p_exact, exact_method = stats.fisher_exact(tab.values)[1], "Fisher"
    else:
        p_exact, exact_method = permutation_chi2_p(tab, n_perm), "permutation"
    out = {"levels": tab.shape[0], "n": int(n), "infected": int(tab[1].sum()),
           "chi2": chi2, "df": dof, "p_chi2": p, "min_expected": expected.min(),
           "chi2_valid": approx_ok, "p_exact": p_exact, "exact_method": exact_method,
           "cramers_V": V}
    if ordered and tab.shape[0] > 2:
        out["z_trend"], out["p_trend"] = trend_test(tab)
    # p to report: chi2 if the approximation holds, otherwise the exact/permutation p
    out["p_report"] = p if approx_ok else p_exact
    return out


def chi2_screen(df, response, predictors, ordered_levels=None, reference=None,
                verbose=True, n_perm=10_000):
    """
    ordered_levels : {var: [levels in order]} for ordinal variables (adds a trend test)
    reference      : {var: reference level} for the odds ratios (default: most frequent)
    """
    ordered_levels = ordered_levels or {}
    reference = reference or {}
    summary, or_tables = [], {}
    for v in predictors:
        tab = create_chi2_table(df, response, v, ordered_levels.get(v))
        if tab.shape[0] < 2 or tab[1].sum() == 0 or tab[0].sum() == 0:
            print(f"Skipping {v}: fewer than 2 levels, or no infected / non-infected dog.")
            continue
        res = compute_tests(tab, ordered=v in ordered_levels, n_perm=n_perm)
        summary.append({"variable": v, **res})
        or_tables[v] = odds_ratios_vs_reference(tab, reference.get(v))
        if verbose:
            prev = (tab[1] / tab.sum(axis=1) * 100).round(1).rename("% infected")
            print(f"=== {v} ===")
            print(pd.concat([tab, prev], axis=1).to_string())
            print(or_tables[v].round(3).to_string())
            print(f"chi2 = {res['chi2']:.2f}, df = {res['df']}, p = {res['p_chi2']:.4f}"
                  f" | {res['exact_method']} p = {res['p_exact']:.4f}"
                  + (f" | trend p = {res['p_trend']:.4f}" if 'p_trend' in res else "")
                  + ("" if res["chi2_valid"] else "  (expected counts too small: use exact p)")
                  + "\n")
    summary = pd.DataFrame(summary).set_index("variable")
    summary["p_holm"] = multipletests(summary["p_report"], method="holm")[1]
    return summary.sort_values("p_report"), or_tables
