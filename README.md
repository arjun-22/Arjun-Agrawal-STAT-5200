**Paper:** Xie, Chengxing, Liang Wu, Zhijie Tong, and Yu Chen. 2026. “How Digital Intelligence Transformation Creates Firm Value: A Real Options Perspective.” *Economic Modelling* 163: 107695. DOI: 10.1016/j.econmod.2026.107695.

## Scope

Reproduce the paper's **four baseline regressions (Table 3)** and **two central moderation regressions (Table 6)** using the authors' publicly released, cleaned firm-year data. 

## Files

| File | Contents |
|---|---|
| `data/data.csv` | Author-released cleaned data: 24,425 firm-year observations, 3,120 firms, 2010–2023 |
| `replicate.py` | Replication script: independently estimates the six regressions |
| `results/table3.csv` | Published versus replicated coefficients, standard errors, R² and N |
| `results/table6.csv` | Published versus replicated DIT×GOV and DIT×EPU interaction estimates, SE and N |
| `STAT5200_Replication.pptx` | Presentation |

## Run

From this directory:

```bash
python3 -m pip install "numpy>=1.25" "pandas>=2.0"
python3 replicate.py
```

The script creates or overwrites only the two comparison CSV files in `results/`. It does not modify the input data.

## Method

- **Table 3:** OLS of Tobin's Q (`TBQ`) on the rescaled DIT index (`10×DIT`). The four columns progressively add firm characteristics, financial fundamentals, and governance variables. The first model uses heteroskedasticity-robust standard errors; the remaining models absorb industry and province-by-year fixed effects (year effects are nested) and cluster standard errors by city.
- **Table 6:** Interaction regressions follow the authors' specifications, including the distinct control variables and fixed effects in each column. DIT is scaled by 10 and GOV by 100, then centered before forming interactions. Table 6, column (1), absorbs year and industry effects; column (2) absorbs industry effects. Both cluster by city.
- **Implementation:** OLS using NumPy; additive fixed effects removed by iterative group demeaning; sandwich standard errors with finite-sample corrections. All regressions use the authors' cleaned `data.csv.`

## Replication results

| Estimate | Published | Replicated | N |
|---|---:|---:|---:|
| Table 3, column (1): DIT | 0.051 | 0.050997 | 24,425 |
| Table 3, column (2): DIT | 0.116 | 0.115554 | 24,425 |
| Table 3, column (3): DIT | 0.123 | 0.122930 | 24,425 |
| Table 3, column (4): DIT | 0.119 | 0.119448 | 24,425 |
| Table 6, column (1): DIT × GOV | 0.002 | 0.001900 | 21,452 |
| Table 6, column (2): DIT × EPU | -0.126 | -0.126182 | 24,425 |

The standard errors also agree with the reported precision; see `results/` for the numeric comparison

## Interpretation and limitations

Reproducing the estimates verifies that the published calculations are recoverable from the released cleaned dataset. It does not validate the authors's causal interpretation of their findings; reverse causality and omitted variables remain relevant concerns.

## Data attribution

Authors' official replication package: Xie, Wu, Tong and Chen (2026), “Replication: How Digital Intelligence Transformation Creates Firm Value: A Real Options Perspective (Original data),” Mendeley Data, version 5, https://data.mendeley.com/datasets/tcjrrk59s2/5. 
