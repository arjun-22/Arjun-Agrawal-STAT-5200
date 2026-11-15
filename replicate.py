"""Reproduce Xie et al. (2026), Tables 3 and 6 using their cleaned data.

Run: python replicate.py
Output: results/table3.csv and results/table6.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "data.csv"
OUT = ROOT / "results"


def remove_fixed_effects(values, groups):
    """Residualization by iterative group demeaning."""
    result = values.copy().astype(float)
    for _ in range(1000):
        previous = result.copy()
        for codes in groups:
            counts = np.bincount(codes)
            for j in range(result.shape[1]):
                means = np.bincount(codes, weights=result[:, j]) / counts
                result[:, j] -= means[codes]
        if np.max(np.abs(result - previous)) < 1e-12:
            return result
    raise RuntimeError("Fixed-effect demeaning did not converge")


def regress(data, variables, fixed_effects, city_clustered=True):
    """OLS, HC1, or CR1 city-clustered standard errors, and fixed effects."""
    columns = list(dict.fromkeys(["TBQ", *variables, *fixed_effects, "City"]))
    d = data[columns].dropna()
    y = d["TBQ"].to_numpy(float)
    X = d[variables].to_numpy(float)
    n = len(d)
    k = len(variables)

    groups = [pd.factorize(d[key])[0] for key in fixed_effects]
    if groups:
        transformed = remove_fixed_effects(np.column_stack([y, X]), groups)
        yy, xx = transformed[:, 0], transformed[:, 1:]
        # Fixed-effect category groups in this dataset are connected.
        fe_rank = sum(len(np.unique(g)) for g in groups) - (len(groups) - 1)
        index = 0
    else:
        yy, xx = y, np.column_stack([np.ones(n), X])
        fe_rank = 1
        index = 1

    beta = np.linalg.lstsq(xx, yy, rcond=None)[0]
    residuals = yy - xx @ beta
    bread = np.linalg.inv(xx.T @ xx)
    if city_clustered:
        clusters = pd.factorize(d["City"])[0]
        G = clusters.max() + 1
        scores = np.zeros((G, xx.shape[1]))
        np.add.at(scores, clusters, xx * residuals[:, None])
        meat = scores.T @ scores
        factor = (G / (G - 1)) * ((n - 1) / (n - k - fe_rank))
    else:
        meat = xx.T @ ((residuals**2)[:, None] * xx)
        factor = n / (n - k - fe_rank)
    se = np.sqrt(np.diag(factor * bread @ meat @ bread))
    r2 = 1 - float(residuals @ residuals) / float(np.sum((y - y.mean()) ** 2))
    names = (["constant"] if not groups else []) + variables
    return {"N": n, "R2": r2,
            "coef": dict(zip(names, beta)), "se": dict(zip(names, se))}


def main():
    data = pd.read_csv(DATA)
    assert data.shape == (24425, 30), "Unexpected data dimensions"
    assert data["Firm"].nunique() == 3120, "Unexpected number of firms"
    assert not data.duplicated(["Firm", "Year"]).any(), "Duplicate firm-year rows"
    data["DIT10"] = data["DIT"] * 10
    data["ProvinceYear"] = data["Province"].astype(str) + "_" + data["Year"].astype(str)

    # Table 3: baseline OLS. Year effects are nested in ProvinceYear.
    base = ["Age", "Size"]
    specifications = [
        (["DIT10"], [], False),
        (["DIT10", *base], ["ProvinceYear", "Industry"], True),
        (["DIT10", *base, "Debt", "ROA", "Cash"], ["ProvinceYear", "Industry"], True),
        (["DIT10", *base, "Debt", "ROA", "Cash", "First", "Board", "Indep"],
         ["ProvinceYear", "Industry"], True),
    ]
    published_t3 = [(0.051, 0.012, 0.001), (0.116, 0.027, 0.209),
                    (0.123, 0.023, 0.341), (0.119, 0.0233, 0.341)]
    table3 = []
    for column, ((variables, effects, clustered), (paper_b, paper_se, paper_r2)) in enumerate(zip(specifications, published_t3), 1):
        result = regress(data, variables, effects, clustered)
        table3.append({"Column": column, "Published_DIT": paper_b,
                       "Replicated_DIT": result["coef"]["DIT10"],
                       "Published_SE": paper_se, "Replicated_SE": result["se"]["DIT10"],
                       "Published_R2": paper_r2, "Replicated_R2": result["R2"],
                       "N": result["N"]})

    # Table 6 uses different control sets and fixed effects from Table 3.
    # In authors' Moderating_data.dta, DIT is multiplied by 10 and GOV by 100.
    data["cDIT"] = data["DIT10"] - data["DIT10"].mean()
    data["cGOV"] = 100 * (data["GOV"] - data["GOV"].mean())
    data["cEPU"] = data["EPU"] - data["EPU"].mean()
    data["DITxGOV"] = data["cDIT"] * data["cGOV"]
    data["DITxEPU"] = data["cDIT"] * data["cEPU"]
    moderators = [
        ("GOV", ["cDIT", "cGOV", "DITxGOV", "Age", "Board", "Debt", "Cash", "First", "Indep"],
         ["Year", "Industry"], "DITxGOV", 0.002, 0.001),
        ("EPU", ["cDIT", "cEPU", "DITxEPU", "Age", "Size", "Cash", "First", "Indep"],
         ["Industry"], "DITxEPU", -0.126, 0.048),
    ]
    table6 = []
    for label, variables, effects, name, paper_b, paper_se in moderators:
        result = regress(data, variables, effects)
        table6.append({"Moderator": label, "Published_interaction": paper_b,
                       "Replicated_interaction": result["coef"][name],
                       "Published_SE": paper_se, "Replicated_SE": result["se"][name],
                       "N": result["N"]})

    OUT.mkdir(exist_ok=True)
    for name, rows in [("table3.csv", table3), ("table6.csv", table6)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / name, index=False, float_format="%.6f")
        print(f"\n{name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.6f}')}")


if __name__ == "__main__":
    main()
