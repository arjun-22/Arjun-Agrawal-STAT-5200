# STAT 5200 — Xie et al. (2026) Replication and Firm-Size Extension

**Paper:** Xie, Chengxing, Liang Wu, Zhijie Tong, and Yu Chen. 2026. “How Digital Intelligence Transformation Creates Firm Value: A Real Options Perspective.” *Economic Modelling* 163: 107695. DOI: [10.1016/j.econmod.2026.107695](https://doi.org/10.1016/j.econmod.2026.107695).

## Scope

This repository contains two related analyses:

1. **Replication:** Reproduce the paper's four baseline regressions (Table 3) and two central moderation regressions (Table 6) using the authors' publicly released, cleaned firm-year data.
2. **Extension:** Test whether firm size moderates the relationship between digital intelligence transformation (DIT) and firm value, extending Table 3, Column (4). 

## Files

| File | Contents |
|---|---|
| `data/data.csv` | Author-released cleaned data: 24,425 firm-year observations, 3,120 firms, 2010–2023 |
| `replicate.py` | Independently estimates the six original regressions |
| `extension.py` | Estimates the DIT × firm-size interaction, sensitivity checks, and marginal effects |
| `paper.pdf` | Extension paper |
| `results/replication_table3.csv` | Published versus replicated coefficients, standard errors, R², and N for Table 3 |
| `results/replication_table6.csv` | Published versus replicated DIT × GOV and DIT × EPU interactions, SE, and N for Table 6 |
| `results/extension_model_comparison.csv` | Extension and sensitivity-check estimates |
| `results/extension_coefficients.csv` | Full extension coefficients and city-clustered inference |
| `results/extension_marginal_effects.csv` | Estimated DIT slopes and confidence intervals by firm-size percentile |
| `results/extension_marginal_effects.png` | Estimated DIT slope by firm size, with 95% confidence band |
| `presentation.pptx` | Replication presentation |

Both scripts use the same `data/data.csv`. All output files and the figure are saved in `results/`.

## Run

From the repository root:

```bash
python3 -m pip install "numpy>=1.25" "pandas>=2.0" "scipy>=1.11" "matplotlib>=3.7"
python3 replicate.py
python3 extension.py
```

`replicate.py`  writes files prefixed with `replication_` and `extension.py` writes files prefixed with `extension_` in `results/`. Neither script modifies the input dataset.

## Method

**Replication**

- **Table 3:** OLS of Tobin's Q (`TBQ`) on the rescaled DIT index (`10 × DIT`). The four columns progressively add firm characteristics, financial fundamentals, and governance variables. The first model uses heteroskedasticity-robust standard errors. The remaining models absorb industry and province-by-year fixed effects (which already absorb year effects) and cluster standard errors by city.
- **Table 6:** Interaction regressions follow the authors' separate specifications. DIT is multiplied by 10 and GOV by 100, then centered before forming the interactions. Column (1) includes year and industry fixed effects; Column (2) includes industry fixed effects. Both use city-clustered standard errors.
- **Implementation:** The original authors' replication package used Stata for regressions and R for parts of data processing and figure preparation. This independently reproduces the published regressions in Python using NumPy, iterative fixed-effect demeaning, and robust or cluster-robust standard errors with finite-sample corrections. It starts from the authors' cleaned data rather than recreating the raw-data merging process.

**Extension**

The extension uses panel OLS with an interaction between rescaled DIT and centered log total assets, retaining the controls and fixed effects from Table 3, Column (4):

$$
TBQ_{it}=\alpha+\beta_1 DIT10_{it}+\beta_2 Size^c_{it}
+\beta_3(DIT10_{it}\times Size^c_{it})+\gamma'X_{it}
+\lambda_{\mathrm{industry}(i)}+\delta_{\mathrm{province}(i),t}+\varepsilon_{it}.
$$

Here `DIT10 = 10 × DIT`, `Size^c = Size − mean(Size)`, and `Size` is log total assets. The remaining controls are `Age`, `Debt`, `ROA`, `Cash`, `First`, `Board`, and `Indep`. Standard errors are clustered by city. The coefficient of interest, $\beta_3$, measures how the estimated DIT–firm-value slope changes with firm size.

## Replication Results

| Estimate | Published | Replicated | N |
|---|---:|---:|---:|
| Table 3, Column (1): DIT | 0.051 | 0.050997 | 24,425 |
| Table 3, Column (2): DIT | 0.116 | 0.115554 | 24,425 |
| Table 3, Column (3): DIT | 0.123 | 0.122930 | 24,425 |
| Table 3, Column (4): DIT | 0.119 | 0.119448 | 24,425 |
| Table 6, Column (1): DIT × GOV | 0.002 | 0.001900 | 21,452 |
| Table 6, Column (2): DIT × EPU | -0.126 | -0.126182 | 24,425 |

## Extension Results

The estimated DIT × firm-size coefficient is 0.058359 (city-clustered SE 0.019509, two-sided $p=0.00296$, $N=24,425$). The fitted DIT10 slopes at the 10th, 50th, and 90th firm-size percentiles are 0.0345, 0.1041, and 0.2075, respectively. Their 95% confidence intervals are reported in `results/extension_marginal_effects.csv` and illustrated in `results/extension_marginal_effects.png`.

### Sensitivity Checks

| Specification | Interaction | City-clustered SE | p-value | N |
|---|---:|---:|---:|---:|
| Primary model | 0.05836 | 0.01951 | 0.0030 | 24,425 |
| Firm fixed effects | 0.08799 | 0.01558 | <0.001 | 24,425 |
| Exclude top and bottom 1% of firm size | 0.04070 | 0.01868 | 0.0300 | 23,935 |
| PCA-based DIT2 | 0.04741 | 0.02185 | 0.0307 | 24,425 |
| DIT3 (multiplied by 10) | 0.14448 | 0.05087 | 0.0048 | 24,425 |
| Current size, lag-eligible sample | 0.05412 | 0.02036 | 0.0082 | 19,654 |
| Previous-year firm size, same sample | 0.05257 | 0.01983 | 0.0084 | 19,654 |

The alternative DIT indices use different scales, so their raw coefficients should not be compared directly. The lagged-size analysis uses only observations with a firm record in the immediately preceding calendar year, and the current-size comparison is reestimated on the same sample.

## Interpretation and Limitations

The replication confirms that the published estimates can be recovered from the released cleaned dataset; it does not validate the original raw-data processing or the paper's causal interpretation.

The extension finds a stronger positive DIT–valuation association among larger firms. This is an observational result, not evidence that increasing firm size causes greater returns to DIT. Reverse causality, omitted time-varying factors, and measurement differences remain possible concerns. Firm fixed effects account for time-invariant firm differences but do not resolve these issues.

## Data Attribution

Authors' official replication package: Xie, Wu, Tong, and Chen (2026), “Replication: How Digital Intelligence Transformation Creates Firm Value: A Real Options Perspective (Original data),” Mendeley Data, version 5: [https://data.mendeley.com/datasets/tcjrrk59s2/5](https://data.mendeley.com/datasets/tcjrrk59s2/5).
