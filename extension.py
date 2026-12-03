"""Extend Xie et al. (2026), Table 3, Column 4, using firm size."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, hstack, csc_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "data.csv"
OUT = ROOT / "results"

CONTROLS = ["Age", "Debt", "ROA", "Cash", "First", "Board", "Indep"]
BASE = ["DIT10", "SizeCentered", *CONTROLS]
EXTENDED = ["DIT10", "SizeCentered", "DITxSize", *CONTROLS]


def fixed_effect_matrix(data, effects):
    """Build sparse indicators for fixed effects."""
    if len(effects) not in (2, 3):
        raise ValueError("Expected two or three fixed-effect groups.")

    first, second = [pd.factorize(data[key])[0] for key in effects[:2]]
    n = len(data)
    n0, n1 = first.max() + 1, second.max() + 1
    # Drop one indicator per connected component.
    rows = np.r_[first, n0 + second]
    cols = np.r_[n0 + second, first]
    adjacency = coo_matrix(
        (np.ones(2 * n), (rows, cols)), shape=(n0 + n1, n0 + n1)
    ).tocsr()
    n_components, labels = connected_components(adjacency, directed=False)
    dropped = set()
    for component in range(n_components):
        members = np.flatnonzero(labels[n0:] == component)
        dropped.add(int(members[0]))

    obs = np.arange(n)
    z0 = coo_matrix((np.ones(n), (obs, first)), shape=(n, n0)).tocsc()
    z1 = coo_matrix((np.ones(n), (obs, second)), shape=(n, n1)).tocsc()
    keep = [j for j in range(n1) if j not in dropped]
    z = hstack([z0, z1[:, keep]], format="csc")
    if len(effects) == 3:
        # Keep industry indicators because some firms change industries.
        extra = pd.get_dummies(data[effects[2]], drop_first=True, dtype=float)
        z = hstack([z, csc_matrix(extra.to_numpy())], format="csc")
    return z


def fit(data, variables, effects, cluster="City"):
    """Fit OLS with city-clustered standard errors."""
    used = list(dict.fromkeys(["TBQ", *variables, *effects, cluster]))
    d = data[used].dropna().copy()
    y = d["TBQ"].to_numpy(float)
    x = d[variables].to_numpy(float)
    n, k = x.shape

    z = fixed_effect_matrix(d, effects)
    # Absorb fixed effects using a sparse projection.
    factor = splu((z.T @ z).tocsc())
    original = np.column_stack([y, x])
    projected = original - z @ factor.solve(np.asarray(z.T @ original))
    yy, xx = projected[:, 0], projected[:, 1:]
    if np.linalg.matrix_rank(xx) < k:
        raise ValueError("The transformed regressors are collinear.")
    beta = np.linalg.lstsq(xx, yy, rcond=None)[0]
    errors = yy - xx @ beta

    inv_xx = np.linalg.inv(xx.T @ xx)
    groups = pd.factorize(d[cluster])[0]
    g = groups.max() + 1
    scores = np.zeros((g, k))
    np.add.at(scores, groups, xx * errors[:, None])
    meat = scores.T @ scores
    dof_correction = (g / (g - 1)) * ((n - 1) / (n - k - z.shape[1]))
    covariance = dof_correction * inv_xx @ meat @ inv_xx
    covariance = (covariance + covariance.T) / 2
    se = np.sqrt(np.diag(covariance))
    t_stat = beta / se
    p = 2 * student_t.sf(np.abs(t_stat), df=g - 1)
    critical = student_t.ppf(0.975, df=g - 1)
    r2 = 1 - float(errors @ errors) / float(((y - y.mean()) ** 2).sum())

    return {
        "variables": variables,
        "coefficients": dict(zip(variables, beta)),
        "se": dict(zip(variables, se)),
        "p": dict(zip(variables, p)),
        "t": dict(zip(variables, t_stat)),
        "lower": dict(zip(variables, beta - critical * se)),
        "upper": dict(zip(variables, beta + critical * se)),
        "covariance": covariance,
        "N": n,
        "clusters": g,
        "fe_columns": z.shape[1],
        "R2": r2,
        "cluster": cluster,
        "effects": effects,
    }


def marginal_effect(model, size, size_mean):
    """Compute the DIT slope and its confidence interval."""
    terms = model["variables"]
    direction = np.zeros(len(terms))
    direction[terms.index("DIT10")] = 1
    direction[terms.index("DITxSize")] = size - size_mean
    coefficients = np.array([model["coefficients"][v] for v in terms])
    slope = float(direction @ coefficients)
    se = float(np.sqrt(direction @ model["covariance"] @ direction))
    crit = student_t.ppf(0.975, df=model["clusters"] - 1)
    return slope, se, slope - crit * se, slope + crit * se


def main():
    data = pd.read_csv(DATA)
    assert data.shape == (24425, 30), "Unexpected input shape"
    assert data["Firm"].nunique() == 3120, "Unexpected number of firms"
    assert not data.duplicated(["Firm", "Year"]).any(), "Duplicate firm-year"

    size_mean = float(data["Size"].mean())
    data["DIT10"] = 10 * data["DIT"]
    data["SizeCentered"] = data["Size"] - size_mean
    data["DITxSize"] = data["DIT10"] * data["SizeCentered"]
    data["ProvinceYear"] = (
        data["Province"].astype(str) + "_" + data["Year"].astype(str)
    )

    # Alternative DIT measures
    data["DIT2xSize"] = data["DIT2"] * data["SizeCentered"]
    data["DIT3_10"] = 10 * data["DIT3"]
    data["DIT3xSize"] = data["DIT3_10"] * data["SizeCentered"]

    # Require consecutive years for lagged size.
    ordered = data.sort_values(["Firm", "Year"])
    prev_year = ordered.groupby("Firm")["Year"].shift(1)
    prev_size = ordered.groupby("Firm")["Size"].shift(1)
    lag = prev_size.where(ordered["Year"] - prev_year == 1)
    data["SizeLag"] = np.nan
    data.loc[ordered.index, "SizeLag"] = lag.to_numpy()
    data["SizeLagCentered"] = data["SizeLag"] - data["SizeLag"].mean()
    data["DITxLagSize"] = data["DIT10"] * data["SizeLagCentered"]
    eligible = data[data["SizeLag"].notna()]

    p1, p99 = data["Size"].quantile([0.01, 0.99])
    # Model specifications
    analyses = [
        ("Table 3 Column 4 (replicated)", data, BASE,
         ["ProvinceYear", "Industry"], "DIT10", None),
        ("Firm-size interaction (primary)", data, EXTENDED,
         ["ProvinceYear", "Industry"], "DIT10", "DITxSize"),
        ("Firm fixed effects", data, EXTENDED,
         ["ProvinceYear", "Firm", "Industry"], "DIT10", "DITxSize"),
        ("Trim 1% of log-size tails", data[data["Size"].between(p1, p99)],
         EXTENDED, ["ProvinceYear", "Industry"], "DIT10", "DITxSize"),
        ("Alternative DIT: PCA index (DIT2)", data,
         ["DIT2", "SizeCentered", "DIT2xSize", *CONTROLS],
         ["ProvinceYear", "Industry"], "DIT2", "DIT2xSize"),
        ("Alternative DIT: DIT3 x 10", data,
         ["DIT3_10", "SizeCentered", "DIT3xSize", *CONTROLS],
         ["ProvinceYear", "Industry"], "DIT3_10", "DIT3xSize"),
        ("Primary on lag-eligible sample", eligible, EXTENDED,
         ["ProvinceYear", "Industry"], "DIT10", "DITxSize"),
        ("Lagged firm-size interaction", data,
         ["DIT10", "SizeLagCentered", "DITxLagSize", *CONTROLS],
         ["ProvinceYear", "Industry"], "DIT10", "DITxLagSize"),
    ]

    comparison_rows, coefficient_rows = [], []
    fitted = {}
    for label, subset, variables, effects, index_var, interaction_var in analyses:
        estimate = fit(subset, variables, effects, "City")
        fitted[label] = estimate
        # Compare interactions on a one-SD DIT scale.
        complete = list(dict.fromkeys(["TBQ", *variables, *effects, "City"]))
        index_sd = float(subset[complete].dropna()[index_var].std(ddof=0))
        b = estimate["coefficients"].get(interaction_var, np.nan)
        bse = estimate["se"].get(interaction_var, np.nan)
        comparison_rows.append({
            "Specification": label,
            "N": estimate["N"],
            "City_clusters": estimate["clusters"],
            "Fixed_effects": " + ".join(effects),
            "DIT_index": index_var,
            "Index_SD": index_sd,
            "Interaction_term": interaction_var or "",
            "R2": estimate["R2"],
            "DIT_index_coef": estimate["coefficients"][index_var],
            "DIT_index_SE": estimate["se"][index_var],
            "Interaction_coef": b,
            "Interaction_SE": bse,
            "Interaction_p": estimate["p"].get(interaction_var, np.nan),
            "Interaction_CI_low": estimate["lower"].get(interaction_var, np.nan),
            "Interaction_CI_high": estimate["upper"].get(interaction_var, np.nan),
            "Interaction_per_1SD_index": b * index_sd,
            "Interaction_per_1SD_index_SE": bse * index_sd,
        })
        for var in variables:
            coefficient_rows.append({
                "Specification": label,
                "Variable": var,
                "Estimate": estimate["coefficients"][var],
                "City_clustered_SE": estimate["se"][var],
                "t_stat": estimate["t"][var],
                "p_value": estimate["p"][var],
                "CI95_lower": estimate["lower"][var],
                "CI95_upper": estimate["upper"][var],
            })

    baseline = fitted["Table 3 Column 4 (replicated)"]
    assert abs(baseline["coefficients"]["DIT10"] - 0.119448495) < 1e-6
    assert abs(baseline["se"]["DIT10"] - 0.023346430) < 1e-6
    primary = fitted["Firm-size interaction (primary)"]
    assert abs(primary["coefficients"]["DITxSize"] - 0.058358681) < 1e-6
    assert fitted["Primary on lag-eligible sample"]["N"] == fitted["Lagged firm-size interaction"]["N"]

    marginal_rows = []
    for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
        size = float(data["Size"].quantile(q))
        slope, se, lo, hi = marginal_effect(primary, size, size_mean)
        marginal_rows.append({
            "Size_percentile": int(round(q * 100)),
            "Log_assets": size,
            "DIT10_slope": slope,
            "SE": se,
            "CI95_lower": lo,
            "CI95_upper": hi,
            "TBQ_change_per_0.01_unscaled_DIT": slope * 0.1,
        })

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparison_rows).to_csv(OUT / "extension_model_comparison.csv", index=False,
                                         float_format="%.9f")
    pd.DataFrame(coefficient_rows).to_csv(OUT / "extension_coefficients.csv", index=False,
                                          float_format="%.9f")
    pd.DataFrame(marginal_rows).to_csv(OUT / "extension_marginal_effects.csv", index=False,
                                       float_format="%.9f")

    low, high = data["Size"].quantile([0.05, 0.95])
    size_grid = np.linspace(low, high, 250)
    effects = np.array([marginal_effect(primary, float(s), size_mean) for s in size_grid])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(size_grid, effects[:, 0], label="Estimated DIT association")
    ax.fill_between(size_grid, effects[:, 2], effects[:, 3], alpha=0.20,
                    label="95% city-clustered confidence interval")
    ax.axhline(0, linewidth=0.8, linestyle="--")
    ax.axvline(size_mean, linewidth=0.8, linestyle=":",
               label="Average log assets")
    percentile_sizes = data["Size"].quantile([.1, .5, .9]).to_numpy()
    percentile_y = np.array([marginal_effect(primary, float(s), size_mean)[0]
                             for s in percentile_sizes])
    ax.scatter(percentile_sizes, percentile_y, s=27, zorder=3)
    ax.set(xlabel="Firm size (natural log of total assets)",
           ylabel="Estimated TBQ slope per unit of (10 × DIT)",
           title="DIT–firm-value association by firm size")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(OUT / "extension_marginal_effects.png", dpi=210)
    plt.close(fig)

    pd.set_option("display.max_columns", None)
    print("\nMODEL COMPARISON\n")
    print(pd.DataFrame(comparison_rows)[["Specification", "N", "Interaction_coef",
                                          "Interaction_SE", "Interaction_p",
                                          "Interaction_per_1SD_index"]].to_string(index=False))
    print("\nMARGINAL DIT SLOPES BY SIZE\n")
    print(pd.DataFrame(marginal_rows).to_string(index=False))


if __name__ == "__main__":
    main()
