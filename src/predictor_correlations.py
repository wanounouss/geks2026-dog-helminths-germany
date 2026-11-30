"""
predictor_correlations.py
=========================
Associations AMONG predictors (categorical and continuous), to reduce
dimensionality BEFORE modelling - without ever looking at the response.

Measures (all on a 0-1 scale, 0 = no association):
  cat  - cat : bias-corrected Cramer's V (Bergsma 2013), symmetric
               + Theil's U (uncertainty coefficient), ASYMMETRIC:
                 U(x|y) = share of the information in x that y provides.
                 U = 1 -> x is fully determined by y (e.g. region by canton).
  num  - num : |Spearman rho|
  cat  - num : correlation ratio eta = sqrt(R^2 of num ~ cat)

Tools:
  1. sparse_levels()        rare levels to merge (frequency only, not the outcome)
  2. association_matrix()   mixed-type matrix + heatmap ordered by clustering
  3. theils_u_matrix()      asymmetric redundancy (nested / derived variables)
  4. gvif(), missing_report() generalised VIF (Fox & Monette 1992): multicollinearity
                            of each variable, all dummies of a factor together
  5. association_clusters() groups of mutually associated variables
"""

# %% 0. Imports ---------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)


def _is_cat(s: pd.Series) -> bool:
    return (not pd.api.types.is_numeric_dtype(s)) or pd.api.types.is_bool_dtype(s)


# %% 1. Pairwise measures -----------------------------------------------------
def cramers_v(x, y, bias_corrected=True):
    """Cramer's V; bias-corrected version (Bergsma 2013) is recommended for small n,
    because the plain V is inflated when there are many levels and few observations."""
    tab = pd.crosstab(x, y).values
    if min(tab.shape) < 2:
        return np.nan
    n = tab.sum()
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    phi2 = chi2 / n
    r, k = tab.shape
    if not bias_corrected:
        return np.sqrt(phi2 / (min(r, k) - 1))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    den = min(rc - 1, kc - 1)
    return np.sqrt(phi2c / den) if den > 0 else np.nan


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return -(p * np.log(p)).sum()


def theils_u(x, y):
    """U(x|y): fraction of the uncertainty (entropy) of x explained by knowing y."""
    tab = pd.crosstab(x, y).values.astype(float)
    h_x = _entropy(tab.sum(axis=1))
    if h_x == 0:
        return 1.0
    n = tab.sum()
    h_x_given_y = sum(
        tab[:, j].sum() / n * _entropy(tab[:, j]) for j in range(tab.shape[1])
    )
    return (h_x - h_x_given_y) / h_x


def correlation_ratio(cat, num):
    """eta: sqrt of the share of variance of `num` explained by the groups of `cat`."""
    num = np.asarray(num, float)
    groups = pd.Series(num).groupby(np.asarray(cat))
    ss_between = sum(len(g) * (g.mean() - num.mean()) ** 2 for _, g in groups)
    ss_total = ((num - num.mean()) ** 2).sum()
    return np.sqrt(ss_between / ss_total) if ss_total > 0 else np.nan


def association(df, a, b):
    d = df[[a, b]].dropna()  # pairwise complete cases
    ca, cb = _is_cat(d[a]), _is_cat(d[b])
    if ca and cb:
        return cramers_v(d[a], d[b]), "V", len(d)
    if not ca and not cb:
        return abs(stats.spearmanr(d[a], d[b])[0]), "rho", len(d)
    cat, num = (a, b) if ca else (b, a)
    return correlation_ratio(d[cat], d[num]), "eta", len(d)


# %% 2. Matrices --------------------------------------------------------------
def association_matrix(df, variables):
    M = pd.DataFrame(np.eye(len(variables)), index=variables, columns=variables)
    kind = pd.DataFrame("", index=variables, columns=variables)
    for i, a in enumerate(variables):
        for b in variables[i + 1 :]:
            v, k, _ = association(df, a, b)
            M.loc[a, b] = M.loc[b, a] = v
            kind.loc[a, b] = kind.loc[b, a] = k
    return M, kind


def theils_u_matrix(df, cat_vars):
    """Row = x, column = y, cell = U(x|y): how much y tells about x."""
    U = pd.DataFrame(np.eye(len(cat_vars)), index=cat_vars, columns=cat_vars)
    for a in cat_vars:
        for b in cat_vars:
            if a != b:
                d = df[[a, b]].dropna()
                U.loc[a, b] = theils_u(d[a], d[b])
    return U


# %% 3. Sparse levels ---------------------------------------------------------
def sparse_levels(df, cat_vars, min_count=10):
    """Levels with fewer than `min_count` observations: candidates for merging with a
    neighbouring / conceptually similar level (decide on meaning, NOT on the outcome)."""
    rows = []
    for v in cat_vars:
        vc = df[v].value_counts(dropna=False)
        for lvl, c in vc.items():
            if c < min_count:
                rows.append(
                    {
                        "variable": v,
                        "level": lvl,
                        "count": int(c),
                        "n_levels": df[v].nunique(),
                    }
                )
    return pd.DataFrame(rows)


# %% 4. Generalised VIF -------------------------------------------------------
def gvif(df, variables):
    """
    Generalised VIF (Fox & Monette 1992) - multicollinearity of each variable with
    ALL the others jointly (pairwise measures can miss this).
    GVIF_j = det(R_jj) * det(R_-j,-j) / det(R), on the correlation matrix of the
    dummy-coded design (complete cases). Compare GVIF^(1/(2*df)) across variables;
    values above ~2.2 (= sqrt(5)) deserve attention, above ~3.2 (= sqrt(10)) are high.
    Variables that are constant in the complete cases are skipped.
    """
    d = df[variables].dropna()
    print(f"GVIF uses the {len(d)} rows complete for all {len(variables)} variables (out of {len(df)}).")
    if len(d) < 2:
        raise ValueError("Fewer than 2 complete rows: check missing values with missing_report().")
    blocks, cols, skipped = {}, [], []
    for v in variables:
        if _is_cat(d[v]):
            dm = pd.get_dummies(d[v].astype(str), drop_first=True, dtype=float)
        else:
            dm = d[[v]].astype(float)
        dm = dm.loc[:, dm.std() > 0]  # drop constant columns
        if dm.shape[1] == 0:
            skipped.append(v)
            continue
        blocks[v] = dm.shape[1]
        cols.append(dm.values)
    if skipped:
        print(f"Skipped (only one level/value in the complete rows): {skipped}")
    X = np.column_stack(cols)
    pos, start = {}, 0
    for v, k in blocks.items():
        pos[v] = list(range(start, start + k))
        start += k
    R = np.corrcoef(X, rowvar=False)
    sign, logdet_R = np.linalg.slogdet(R)
    if sign <= 0 or not np.isfinite(logdet_R):
        raise ValueError(
            "Design is singular: perfectly redundant variables, or more design columns "
            f"than complete rows ({X.shape[1]} columns, {len(d)} rows)."
        )
    out = []
    for v, idx in pos.items():
        rest = [i for i in range(X.shape[1]) if i not in idx]
        ld1 = np.linalg.slogdet(R[np.ix_(idx, idx)])[1]
        ld2 = np.linalg.slogdet(R[np.ix_(rest, rest)])[1] if rest else 0.0
        g = np.exp(ld1 + ld2 - logdet_R)
        out.append({"variable": v, "df": len(idx), "GVIF": g, "GVIF^(1/2df)": g ** (1 / (2 * len(idx)))})
    return pd.DataFrame(out).set_index("variable").sort_values("GVIF^(1/2df)", ascending=False)


def missing_report(df, variables):
    """Missing values per variable, and the number of complete rows if each variable
    were removed (shows which variables cost the most rows in complete-case analyses)."""
    rows = []
    for v in variables:
        others = [w for w in variables if w != v]
        rows.append(
            {
                "variable": v,
                "n_missing": int(df[v].isna().sum()),
                "complete_rows_if_removed": len(df[others].dropna()),
            }
        )
    print(f"Complete rows with all variables: {len(df[variables].dropna())} / {len(df)}")
    return pd.DataFrame(rows).set_index("variable").sort_values("complete_rows_if_removed", ascending=False)


# %% 5. Clusters of associated variables --------------------------------------
def association_clusters(M, threshold=0.5, method="average"):
    """Hierarchical clustering on distance = 1 - association. Variables joined at an
    association >= threshold end up in the same cluster."""
    D = 1 - M.fillna(0).values
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    labels = fcluster(Z, t=1 - threshold, criterion="distance")
    cl = pd.Series(labels, index=M.index, name="cluster")
    groups = [list(g.index) for _, g in cl.groupby(cl) if len(g) > 1]
    return groups, Z


def plot_association_heatmap(M, Z, path="predictor_associations.png", annotate_min=0.3):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    order = dendrogram(Z, no_plot=True, labels=list(M.index))["ivl"]
    Mo = M.loc[order, order]
    # single-hue sequential ramp: near-white (no association) -> dark blue (strong)
    cmap = LinearSegmentedColormap.from_list(
        "seq_blue", ["#f7f9fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    )

    n = len(order)
    fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.55 * n + 1.5))
    im = ax.imshow(Mo.values, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(n), order, rotation=60, ha="right", fontsize=9, color="#333")
    ax.set_yticks(range(n), order, fontsize=9, color="#333")
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)  # 2px gaps between cells
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(n):
        for j in range(n):
            v = Mo.values[i, j]
            if i != j and v >= annotate_min:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.55 else "#1a1a1a",
                )
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Association (Cramér's V / η / |ρ|)", fontsize=9, color="#333")
    cb.outline.set_visible(False)
    ax.set_title(
        "Association between predictors (ordered by clustering)",
        fontsize=11,
        loc="left",
        color="#1a1a1a",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
