# SVI Volatility Surface Fitting Using Bloomberg `.SPX` Options Data

**Quantitative Calibration, Bid-Ask Microstructure Penalization, Temporal Ridge Regularization, and Static No-Arbitrage Diagnostics**

---

## Project Metadata & Overview

* **Author:** Youze Li (Department of Pure Mathematics and Mathematical Statistics / Faculty of Mathematics, University of Cambridge)
* **Data Source:** Bloomberg Terminal (University Library) — Ticker: `.SPX` (S&P 500 Index Options) via `OMON` Function
* **Observation Date & Snapshots:** 09 October 2026 across 3 Intraday Snapshots (`15:52`, `16:14`, `16:31`) and 5 Expiries (`7d`, `52d`, `83d`, `173d`, `356d`)
* **Total Dataset Size:** 15 Raw `OMON` CSV Files (`6,369` Raw Option Chain Rows $\rightarrow$ `5,688` Cleaned Out-of-the-Money Option Quotes)
* **Python Stack:** `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`

---

## Repository Structure & Quickstart

### Directory Layout

```text
project_root/
├── code/
│   └── svi_bloomberg_project.py
├── data/
│   ├── 15.52/
│   │   └── SPX_OMON_*.csv
│   ├── 16.14/
│   │   └── SPX_OMON_*.csv
│   └── 16.31/
│       └── SPX_OMON_*.csv
├── output/
│   ├── charts/
│   │   ├── 1_svi_smiles_iv_and_total_variance.png
│   │   ├── 2_parameter_evolution_comparison.png
│   │   ├── 3_residuals_and_bid_ask_violations.png
│   │   ├── 4_calibration_error_heatmap.png
│   │   ├── 5_3d_volatility_surfaces.png
│   │   ├── 6_static_arbitrage_diagnostics.png
│   │   └── 7_all_15_smiles_model_comparison.png
│   ├── data_provenance_table.csv
│   ├── cleaned_spx_option_chain_quotes.csv
│   ├── svi_parameters_unpenalized.csv
│   ├── svi_parameters_bid_ask_only.csv
│   ├── svi_parameters_full_regularized.csv
│   ├── svi_parameters_total_variance_mode.csv
│   ├── svi_fitted_quotes_and_diagnostics.csv
│   └── hyperparameter_sensitivity_grid.csv
└── README.md
```

### Installation & Execution

```bash
pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn
python code/svi_bloomberg_project.py
```

---

## 1. Executive Summary

This repository documents the end-to-end design, mathematical formulation, empirical calibration, and robustness evaluation of a Stochastic Volatility Inspired (SVI) implied volatility surface model built from real S&P 500 (`.SPX`) index option chains exported from the Bloomberg Terminal using the `OMON` function. Rather than relying on synthetic or pre-cleaned datasets, the pipeline directly parses 15 raw Bloomberg `OMON` CSV files across five maturities (`7d` to `356d`) and three intraday timestamps (`15:52`, `16:14`, and `16:31` on 09 October 2026), infers underlying spot and forward prices via Put-Call Parity, and numerically inverts the Black-Scholes/Black-76 option pricing formula to recover bid, mid, and ask implied volatilities.

1. **Black-Scholes Implied Volatility Recovery Resolves Incomplete Terminal Exports:** In raw Bloomberg `OMON` exports from the `15:52` snapshot, over 85% of the pre-computed implied volatility cells (`IVM`, `IVB`, `IVA`) on the 52-day and 83-day maturities were blank because the terminal had not finished populating analytical Greeks prior to export. However, raw Bid, Ask, and Mid prices were 100% populated. Numerically inverting the Black-76 formula via Brent's method recovers all `5,688` liquid out-of-the-money (OTM) option implied volatilities with sub-basis-point precision.
2. **Dual-Space Calibration (Implied Volatility vs. Total Implied Variance):** The calibration engine supports fitting directly in Implied Volatility space (`fit_target='iv'`) as well as in Total Variance space (`fit_target='total_variance'`, normalized by $1/T^2$). Both formulations achieve an average goodness-of-fit of $R^2 = 0.9998$ across the surface, with IV-space calibration achieving slightly lower mean RMSE (`9.99 bps` vs. `10.13 bps`) and tighter bid-ask compliance (`3.30 bps` vs. `3.87 bps`).
3. **88.04% Reduction in Parameter Instability via Temporal Ridge Regularization:** Under unpenalized nonlinear least squares ($\lambda = 0, \eta = 0$), structural collinearity among the five SVI parameters $(a, b, \rho, m, \sigma)$ causes severe parameter jumping across consecutive snapshots (cumulative $L_2$ jump norm of `1.1901`, rising to `1.8450` under bid-ask penalization alone). Introducing a ridge penalty ($\lambda = 5 \times 10^{-4}$) alongside a bid-ask violation penalty ($\eta = 25$) reduces cumulative parameter jumping by **88.04%** (down to `0.1424`), decreases mean bid-ask violations by **13.48%** (from `3.81 bps` to `3.30 bps`), and lowers mean mid-IV RMSE from `11.53 bps` to `9.99 bps`.
4. **Exact Static No-Arbitrage Verification (Calendar & Butterfly Arbitrage):** Across all 15 calibrated slices, total implied variance $w(k, T)$ increases strictly with maturity $T$ (confirming zero calendar spread arbitrage), the Gatheral-Jacquier (2014) butterfly density function remains strictly positive everywhere ($\min g(k) = +0.0322 > 0$, confirming zero static butterfly arbitrage), and Roger Lee's (2004) asymptotic wing-slope bound $b(1 + |\rho|) \le 2$ is satisfied with a wide safety margin ($\max = 0.3341$).

---

## 2. Data Provenance, Forward Inference & Microstructure Cleaning

### 2.1 Bloomberg Terminal `OMON` Data Provenance

Option chain data was collected manually from the Bloomberg Terminal in the university library using the `.SPX` index ticker and the `OMON` function on 09 October 2026. The 15 exported CSV files are organized into three chronological snapshot folders (`15.52`, `16.14`, and `16.31`), each containing five option expiries: `16-Oct-26` (`7d`), `30-Nov-26` (`52d`), `31-Dec-26` (`83d`), `31-Mar-27` (`173d`), and `30-Sep-27` (`356d`).

| Folder | File Name | Header Export String | Snapshot Time | Expiry | DTE | Raw | Clean | Spot $S_0$ | Fwd $F$ | $r$ (%) | $q$ (%) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15.52` | `SPX_OMON_20261009_16-Oct-26 (7d)_15.52.csv` | `Calls(exported 15:52 09/10/2026)` | `2026-10-09 15:52` | `16-Oct-26` | 7 | 500 | 304 | 7790.13 | 7793.72 | 4.32% | 1.92% |
| `15.52` | `SPX_OMON_20261009_30-Nov-26 (52d)_15.52.csv` | `Calls(exported 15:52 09/10/2026)` | `2026-10-09 15:52` | `30-Nov-26` | 52 | 482 | 470 | 7787.21 | 7825.58 | 4.32% | 0.87% |
| `15.52` | `SPX_OMON_20261009_30-Sep-27 (356d)_15.52.csv` | `Calls(exported 15:52 09/10/2026)` | `2026-10-09 15:52` | `30-Sep-27` | 356 | 445 | 433 | 7768.99 | 8099.38 | 4.71% | 0.44% |
| `15.52` | `SPX_OMON_20261009_31-Dec-26 (83d)_15.52.csv` | `Calls(exported 15:52 09/10/2026)` | `2026-10-09 15:52` | `31-Dec-26` | 83 | 500 | 498 | 7786.07 | 7851.50 | 4.32% | 0.64% |
| `15.52` | `SPX_OMON_20261009_31-Mar-27 (173d)_15.52.csv` | `Calls(exported 15:52 09/10/2026)` | `2026-10-09 15:52` | `31-Mar-27` | 173 | 20 | 20 | 7778.89 | 7925.15 | 4.46% | 0.53% |
| `16.14` | `SPX_OMON_20261009_16-Oct-26 (7d)_16.14.csv` | `Calls(16:10` | `2026-10-09 16:14` | `16-Oct-26` | 7 | 500 | 306 | 7795.67 | 7801.48 | 4.32% | 0.44% |
| `16.14` | `SPX_OMON_20261009_30-Nov-26 (52d)_16.14.csv` | `Calls(16:10` | `2026-10-09 16:14` | `30-Nov-26` | 52 | 482 | 470 | 7793.72 | 7833.57 | 4.32% | 0.74% |
| `16.14` | `SPX_OMON_20261009_30-Sep-27 (356d)_16.14.csv` | `Calls(16:10` | `2026-10-09 16:14` | `30-Sep-27` | 356 | 445 | 433 | 7776.89 | 8108.41 | 4.71% | 0.43% |
| `16.14` | `SPX_OMON_20261009_31-Dec-26 (83d)_16.14.csv` | `Calls(16:10` | `2026-10-09 16:14` | `31-Dec-26` | 83 | 500 | 500 | 7793.08 | 7859.28 | 4.32% | 0.60% |
| `16.14` | `SPX_OMON_20261009_31-Mar-27 (173d)_16.14.csv` | `Calls(16:10` | `2026-10-09 16:14` | `31-Mar-27` | 173 | 500 | 500 | 7787.46 | 7934.63 | 4.47% | 0.52% |
| `16.31` | `SPX_OMON_20261009_16-Oct-26 (7d).csv` | `Calls(16:31 09/10)` | `2026-10-09 16:31` | `16-Oct-26` | 7 | 500 | 308 | 7798.86 | 7802.72 | 4.32% | 1.74% |
| `16.31` | `SPX_OMON_20261009_30-Nov-26 (52d)_16.31.csv` | `Calls(16:31 09/10)` | `2026-10-09 16:31` | `30-Nov-26` | 52 | 20 | 13 | 7796.67 | 7835.19 | 4.32% | 0.86% |
| `16.31` | `SPX_OMON_20261009_30-Sep-27 (356d)_16.31.csv` | `Calls(16:31 09/10)` | `2026-10-09 16:31` | `30-Sep-27` | 356 | 445 | 433 | 7780.09 | 8110.16 | 4.71% | 0.45% |
| `16.31` | `SPX_OMON_20261009_31-Dec-26 (83d)_16.31.csv` | `Calls(16:31 09/10)` | `2026-10-09 16:31` | `31-Dec-26` | 83 | 500 | 500 | 7795.23 | 7861.10 | 4.32% | 0.62% |
| `16.31` | `SPX_OMON_20261009_31-Mar-27 (173d)_16.31.csv` | `Calls(16:31 09/10)` | `2026-10-09 16:31` | `31-Mar-27` | 173 | 500 | 500 | 7789.77 | 7936.61 | 4.47% | 0.53% |

### 2.2 Put-Call Parity Forward Inference & Black-Scholes IV Inversion

Standard Bloomberg `OMON` CSV exports provide the contract size ($\text{CSize} = 100$), implied dividend yield ($\text{IDiv} = q$), and risk-free interest rate ($\text{R} = r$) in Line 3 of the file header, but omit an explicit column for the contemporaneous S&P 500 spot price $S_t$. To avoid external data dependencies, we recover the exact implied forward price $F_t(T)$ and spot level $S_t$ for each expiry and snapshot directly from the option chain via Put-Call Parity across the 25 liquid strikes closest to at-the-money (minimum $|C_{\text{mid}} - P_{\text{mid}}|$):

$$F_t(T) = \operatorname{median}_{K \text{ near ATM}} \Big[ K + e^{rT} \big(C_{\text{mid}}(K) - P_{\text{mid}}(K)\big) \Big], \qquad S_t = F_t(T) e^{-(r - q)T}$$

Across the three snapshots, the recovered S&P 500 spot index exhibits a consistent, calm intraday rally from $S_t \approx 7,788$ at `15:52` to $S_t \approx 7,794$ at `16:14` and $S_t \approx 7,796$ at `16:31`. Using $F_t(T)$, we compute both forward moneyness $M = K / F_t(T)$ and log-moneyness $k = \ln(K / F_t(T))$, and invert the European Black-76 option pricing formula numerically using Brent's root-finding algorithm (`scipy.optimize.brentq`) on $[10^{-4}, 3.0]$ for every Bid, $\text{Mid} = (\text{Bid} + \text{Ask})/2$, and Ask quote:

$$C_{\text{BS}}(F, K, T, r, \sigma) = e^{-rT} \big[ F N(d_1) - K N(d_2) \big], \qquad d_{1,2} = \frac{\ln(F/K) \pm \tfrac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}$$

### 2.3 Four-Stage Data Cleaning Protocol

* **Stage 1 — Out-of-the-Money (OTM) Contract Selection:** In-the-money options carry large intrinsic value, wider dollar bid-ask spreads, and lower relative vega liquidity. We retain OTM Puts for $K < F_t(T)$ and OTM Calls for $K \ge F_t(T)$, producing a smooth, continuous smile across $k = 0$.
* **Stage 2 — Zero-Bid & Crossed Quote Removal:** All strikes with $\text{Bid} \le \$0.05$, missing quotes, or $\text{Ask} \le \text{Bid}$ (such as deep OTM puts on `16-Oct-26` quoted at $\$0.00$ bid / $\$0.05$ ask) are removed.
* **Stage 3 — Relative Spread & Intrinsic Bound Filtering:** Stale or illiquid quotes with relative bid-ask spread $(\text{Ask} - \text{Bid}) / \text{Mid} > 60\%$ or prices violating static intrinsic bounds ($\text{Price} \le e^{-rT} \max(\pm(F - K), 0) + 10^{-5}$) are discarded.
* **Stage 4 — Log-Moneyness Domain Truncation:** Quotes are restricted to the liquid log-moneyness window $k \in [-0.55, +0.25]$, yielding `5,688` clean OTM option quotes across the 15 slices.

---

## 3. Mathematical Framework: SVI Parameterization & Arbitrage Theory

### 3.1 Raw SVI Parameterization

Following Gatheral (2004), for a given maturity $T$ and log-moneyness $k = \ln(K / F)$, the raw Stochastic Volatility Inspired (SVI) parameterization models total implied variance $w(k; \theta) = \sigma_{\text{imp}}^2(k) T$ as a hyperbola:

$$w(k; \theta) = a + b \left[ \rho(k - m) + \sqrt{(k - m)^2 + \sigma^2} \right], \qquad \theta = (a, b, \rho, m, \sigma)$$

Each parameter governs a distinct geometric feature of the implied variance smile:
* $a \in \mathbb{R}$ sets the vertical variance level;
* $b \ge 0$ determines the angle between the left and right wing asymptotes (with asymptotic slopes $dw/dk \to b(\rho - 1)$ as $k \to -\infty$ and $dw/dk \to b(\rho + 1)$ as $k \to +\infty$);
* $\rho \in (-1, 1)$ controls the clockwise rotation/skew of the smile (negative $\rho$ captures the equity put skew);
* $m \in \mathbb{R}$ shifts the smile vertex horizontally;
* $\sigma > 0$ controls the smoothness and ATM curvature at $k = m$.

### 3.2 Three-Term Regularized Calibration Objective (IV & Total Variance Modes)

To calibrate $\theta_t$ across sequential snapshots $t = 1, \dots, S$ without overfitting market microstructure noise or suffering unstable parameter jumps between snapshots, `fit_svi_surface()` minimizes a three-part objective function:

$$\mathcal{L}(\theta_t) = \frac{1}{N_t}\sum_{i=1}^{N_t} \big(\hat{y}_i(\theta_t) - y_{i,\text{mid}}\big)^2 + \frac{\eta}{N_t}\sum_{i=1}^{N_t} \Big[ \max(0, y_{i,\text{bid}} - \hat{y}_i)^2 + \max(0, \hat{y}_i - y_{i,\text{ask}})^2 \Big] + \lambda \|\theta_t - \theta_{t-1}\|_2^2$$

* **Implied Volatility Mode (`fit_target='iv'`):** $\hat{y}_i = \sqrt{w(k_i; \theta_t) / T}$ is matched against market Black-Scholes implied volatilities $(\sigma_{\text{bid}}, \sigma_{\text{mid}}, \sigma_{\text{ask}})$.
* **Total Variance Mode (`fit_target='total_variance'`):** $\hat{y}_i = w(k_i; \theta_t)$ is matched directly against market total variances $w_i = \sigma_i^2 T$, scaled by $1 / T^2$ so that the weighting hyperparameters $(\lambda, \eta)$ maintain identical units across maturities.

Constrained optimization is performed via `L-BFGS-B` subject to $a \in [-0.5, 1.5]$, $b \in [10^{-5}, 2.0]$, $\rho \in [-0.999, 0.999]$, $m \in [-0.5, 0.5]$, and $\sigma \in [10^{-3}, 1.0]$.

### 3.3 Static No-Arbitrage Conditions (Calendar, Butterfly & Roger Lee Bounds)

A valid implied volatility surface must be free of static arbitrage:
1. **Calendar Spread No-Arbitrage:** Total variance must be non-decreasing with maturity at fixed moneyness ($\partial w(k, T) / \partial T \ge 0$).
2. **Roger Lee's (2004) Moment Formula:** Asymptotic wing slopes must not exceed 2, i.e., $b(1 + |\rho|) \le 2$.
3. **Gatheral & Jacquier (2014) Butterfly Condition:** Absence of static butterfly arbitrage is equivalent to non-negativity of the risk-neutral density function $g(k) \ge 0$ for all $k$:

$$g(k) = \left( 1 - \frac{k w'(k)}{2 w(k)} \right)^2 - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{1}{2} w''(k) \ge 0$$

---

## 4. Empirical Calibration Results & Surface Diagnostics

### 4.1 Implied Volatility Smiles, Total Variance Curves & Complete 15-Slice Comparison

* **Figure 1 (`1_svi_smiles_iv_and_total_variance.png`):** Fitted SVI implied volatility smiles (top row) and total variance curves $w(k)$ (bottom row) across all five expiries at the `16:14` snapshot.
* **Figure 2 / Chart 7 (`7_all_15_smiles_model_comparison.png`):** Complete 15-slice grid (5 expiries $\times$ 3 snapshots) comparing the Unpenalized ($\lambda = 0, \eta = 0$), Bid-Ask Penalized Only ($\lambda = 0, \eta = 25$), and Full Regularized ($\lambda = 5 \times 10^{-4}, \eta = 25$) models—demonstrating tight adherence to the market mid-IV smile and bid-ask band across all maturities and timestamps.

### 4.2 Fitted SVI Parameters, Goodness-of-Fit & Arbitrage Diagnostics

The table below reports the calibrated SVI parameters $(a, b, \rho, m, \sigma)$, fitting error metrics (`RMSE` in bps, `scikit-learn` $R^2$), bid-ask violation diagnostics (`Viol` in bps), static arbitrage metrics (minimum Gatheral-Jacquier butterfly density $\min g(k)$ and Roger Lee wing slope bound $b(1 + |\rho|)$), and consecutive snapshot $L_2$ parameter jump norms $\|\Delta\theta\|_2$ for the **Full Regularized Model** ($\lambda = 5 \times 10^{-4}, \eta = 25$).

| Expiry | DTE | Snap | $N$ | $a$ | $b$ | $\rho$ | $m$ | $\sigma$ | RMSE (bps) | $R^2$ | Viol (bps) | Min $g(k)$ | Lee | $\|\Delta\theta\|_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16-Oct-26` | 7 | `15:52` | 304 | -0.0017 | 0.0228 | -0.3988 | -0.0245 | 0.0867 | 21.62 | 0.9997 | 4.61 | 0.0367 | 0.0318 | — |
| `16-Oct-26` | 7 | `16:14` | 306 | -0.0016 | 0.0225 | -0.3987 | -0.0247 | 0.0866 | 24.82 | 0.9995 | 4.88 | 0.0365 | 0.0315 | 0.0003 |
| `16-Oct-26` | 7 | `16:31` | 308 | -0.0016 | 0.0228 | -0.3926 | -0.0247 | 0.0847 | 27.69 | 0.9994 | 6.84 | 0.0322 | 0.0317 | 0.0065 |
| `30-Nov-26` | 52 | `15:52` | 470 | -0.0271 | 0.1018 | 0.0511 | 0.0768 | 0.2823 | 9.25 | 0.9999 | 3.50 | 0.1083 | 0.1070 | — |
| `30-Nov-26` | 52 | `16:14` | 470 | -0.0272 | 0.1019 | 0.0512 | 0.0766 | 0.2823 | 9.52 | 0.9999 | 3.51 | 0.1078 | 0.1072 | 0.0003 |
| `30-Nov-26` | 52 | `16:31` | 13 | -0.0285 | 0.1048 | 0.0508 | 0.0767 | 0.2819 | 3.54 | 0.9999 | 0.00 | 0.0932 | 0.1101 | 0.0032 |
| `31-Dec-26` | 83 | `15:52` | 498 | -0.0078 | 0.0673 | -0.3416 | 0.0217 | 0.1676 | 6.61 | 0.9999 | 2.94 | 0.1974 | 0.0902 | — |
| `31-Dec-26` | 83 | `16:14` | 500 | -0.0070 | 0.0657 | -0.3389 | 0.0234 | 0.1581 | 5.42 | 0.9999 | 2.32 | 0.2014 | 0.0880 | 0.0102 |
| `31-Dec-26` | 83 | `16:31` | 500 | -0.0069 | 0.0656 | -0.3385 | 0.0231 | 0.1572 | 5.42 | 0.9999 | 2.23 | 0.2010 | 0.0878 | 0.0010 |
| `31-Mar-27` | 173 | `15:52` | 20 | -0.0024 | 0.0951 | -0.4789 | -0.0236 | 0.0953 | 1.23 | 0.9999 | 0.00 | 0.1198 | 0.1407 | — |
| `31-Mar-27` | 173 | `16:14` | 500 | -0.0080 | 0.0863 | -0.4951 | 0.0250 | 0.1950 | 7.63 | 0.9998 | 4.17 | 0.2115 | 0.1290 | 0.1126 |
| `31-Mar-27` | 173 | `16:31` | 500 | -0.0088 | 0.0873 | -0.4947 | 0.0242 | 0.2022 | 7.51 | 0.9998 | 3.95 | 0.2086 | 0.1305 | 0.0074 |
| `30-Sep-27` | 356 | `15:52` | 433 | -0.0554 | 0.2603 | 0.2809 | 0.2454 | 0.2900 | 6.41 | 0.9998 | 3.47 | 0.2608 | 0.3335 | — |
| `30-Sep-27` | 356 | `16:14` | 433 | -0.0554 | 0.2605 | 0.2809 | 0.2451 | 0.2900 | 6.60 | 0.9997 | 3.54 | 0.2601 | 0.3337 | 0.0003 |
| `30-Sep-27` | 356 | `16:31` | 433 | -0.0555 | 0.2608 | 0.2809 | 0.2447 | 0.2901 | 6.56 | 0.9997 | 3.55 | 0.2596 | 0.3341 | 0.0005 |

### 4.3 Parameter Stability Across Time Snapshots (Unpenalized vs. Ridge-Regularized)

Chart 2 (`2_parameter_evolution_comparison.png`) illustrates the temporal evolution of the five SVI parameters across `15:52` $\rightarrow$ `16:14` $\rightarrow$ `16:31`. Under unpenalized fitting, strong collinearity between vertical shift $a$, wing slope $b$, and curvature $\sigma$ causes parameters on `31-Dec-26` and `16-Oct-26` to jump sharply at `16:14` and revert at `16:31`. Furthermore, when the `30-Nov-26` (`52d`) export at `16:31` is truncated to 13 OTM put strikes, the unpenalized optimizer loses right-wing anchoring and jumps violently ($\rho$ plunges from `+0.05` to `-0.50`). Under ridge regularization ($\lambda = 5 \times 10^{-4}$), the penalty $\lambda \|\theta_t - \theta_{t-1}\|_2^2$ locks every expiry onto a smooth trajectory, cutting cumulative parameter jumping across the surface by **88.04%** (from `1.1901` to `0.1424`).

### 4.4 Residual Structure, Bid-Ask Violation Corridors & Static Arbitrage Plots

* **Chart 3 (`3_residuals_and_bid_ask_violations.png`):** Plots strike-by-strike implied volatility residuals (fitted minus mid IV, in bps) against the $\pm 0.5 \times (\text{ask\_iv} - \text{bid\_iv})$ bid-ask spread corridor.
* **Charts 4 & 5 (`4_calibration_error_heatmap.png`, `5_3d_volatility_surfaces.png`):** Present the 2D RMSE heatmap alongside the 3D market and SVI-fitted volatility surfaces.
* **Chart 6 (`6_static_arbitrage_diagnostics.png`):** Confirms strict monotonicity of total variance $w(k, T)$ across maturity and non-negativity of the Gatheral-Jacquier butterfly density $g(k) \ge 0$ across all expiries at `2026-10-09 16:14`.

---

## 5. Hyperparameter Robustness & Sensitivity Analysis ($\lambda$ vs. $\eta$)

We evaluate a 24-configuration grid across $\lambda_{\text{ridge}} \in \{0, 10^{-4}, 5 \times 10^{-4}, 10^{-3}, 5 \times 10^{-3}\}$, $\eta_{\text{bid\_ask}} \in \{0, 5, 25, 100\}$, and both target spaces (`fit_target='iv'` and `fit_target='total_variance'`).

| Target Space | Ridge $\lambda$ | Bid-Ask $\eta$ | Mean RMSE (bps) | Mean $R^2$ | Mean Viol (bps) | Total $\|\Delta\theta\|_2$ | Min $g(k)$ | Max Lee Wing |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iv` | 0.0000 | 0.0 | 11.53 | 0.99970 | 3.81 | 1.1901 | 0.0261 | 0.1687 |
| `iv` | 0.0000 | 5.0 | 10.30 | 0.99975 | 3.45 | 1.1741 | 0.0321 | 0.1697 |
| `iv` | 0.0000 | 25.0 | 11.43 | 0.99971 | 3.58 | 1.8450 | 0.0194 | 0.3335 |
| `iv` | 0.0000 | 100.0 | 10.39 | 0.99976 | 3.23 | 0.9821 | 0.0314 | 0.4000 |
| `iv` | 0.0001 | 0.0 | 11.69 | 0.99970 | 3.96 | 0.1131 | 0.0260 | 0.1686 |
| `iv` | 0.0001 | 5.0 | 9.75 | 0.99978 | 3.26 | 0.1263 | 0.0303 | 0.1696 |
| `iv` | 0.0001 | 25.0 | 9.88 | 0.99979 | 3.27 | 0.2177 | 0.0340 | 0.3341 |
| `iv` | 0.0001 | 100.0 | 10.06 | 0.99978 | 3.25 | 0.2806 | 0.0332 | 0.3330 |
| `iv` | 0.0005 | 0.0 | 12.07 | 0.99967 | 4.18 | 0.0947 | 0.0260 | 0.1686 |
| `iv` | 0.0005 | 5.0 | 9.83 | 0.99978 | 3.29 | 0.1179 | 0.0303 | 0.1698 |
| `iv` | 0.0005 | 25.0 | 9.99 | 0.99978 | 3.30 | 0.1424 | 0.0322 | 0.3341 |
| `iv` | 0.0005 | 100.0 | 10.19 | 0.99978 | 3.23 | 0.1488 | 0.0290 | 0.3330 |
| `iv` | 0.0010 | 0.0 | 12.41 | 0.99964 | 4.44 | 0.0823 | 0.0259 | 0.1686 |
| `iv` | 0.0010 | 5.0 | 9.92 | 0.99977 | 3.38 | 0.1211 | 0.0331 | 0.1698 |
| `iv` | 0.0010 | 25.0 | 10.01 | 0.99978 | 3.29 | 0.1556 | 0.0311 | 0.3341 |
| `iv` | 0.0010 | 100.0 | 10.20 | 0.99978 | 3.24 | 0.1564 | 0.0290 | 0.3334 |
| `iv` | 0.0050 | 0.0 | 13.44 | 0.99952 | 5.16 | 0.0558 | 0.0259 | 0.1686 |
| `iv` | 0.0050 | 5.0 | 10.51 | 0.99972 | 3.80 | 0.0926 | 0.0315 | 0.1698 |
| `iv` | 0.0050 | 25.0 | 10.21 | 0.99977 | 3.43 | 0.1356 | 0.0343 | 0.3340 |
| `iv` | 0.0050 | 100.0 | 10.08 | 0.99978 | 3.29 | 0.1636 | 0.0332 | 0.3332 |
| `total_variance` | 0.0000 | 0.0 | 217.15 | 0.71633 | 181.06 | 0.2599 | -0.0556 | 0.1754 |
| `total_variance` | 0.0000 | 25.0 | 10.67 | 0.99972 | 3.95 | 0.9916 | 0.0293 | 0.1769 |
| `total_variance` | 0.0005 | 0.0 | 219.33 | 0.71601 | 182.22 | 0.0927 | -0.0556 | 0.1664 |
| `total_variance` | 0.0005 | 25.0 | 10.13 | 0.99975 | 3.87 | 0.1320 | 0.0294 | 0.1765 |

---

## 6. Further Empirical Inquiry & Robustness Questions

Below we examine a series of empirical questions regarding market data quality, microstructure noise, parameter stability, and surface smoothness using evidence from our 15 Bloomberg `OMON` datasets:

* **Q1. How clean is the raw Bloomberg `OMON` options data?**
  Raw Bloomberg `OMON` exports contain three practical market-data imperfections: (i) in the `15:52` snapshot, $>85\%$ of the pre-calculated `IVM`/`IVB`/`IVA` cells on the `52d` and `83d` expiries were blank despite 100% complete Bid/Ask/Mid price quotes; (ii) deep OTM puts on short-dated expiries contain zero-bid quotes ($\$0.00$ bid / $\$0.05$ ask) and wide relative spreads; and (iii) two files (`31-Mar-27` at `15:52` and `30-Nov-26` at `16:31`) truncated at 20 rows during terminal export. Backing out Black-Scholes IVs numerically and applying our 4-stage OTM filter yields `5,688` clean quotes.

* **Q2. Are bid-ask spreads wider for short-dated or far out-of-the-money options?**
  Yes. Because Black-Scholes vega scales with $\sqrt{T}$ and Gaussian density $\varphi(d_1)$, short-dated (`7d`) options have a median implied volatility bid-ask spread of `40.28 bps` (and $>150\text{ bps}$ in far OTM puts $k < -0.15$), whereas longer-dated options have tight median spreads of `6.41 bps` (`52d`), `4.53 bps` (`83d`), `3.90 bps` (`173d`), and `3.63 bps` (`356d`) near ATM, widening to `20–40 bps` in the deep wings.

* **Q3. Which strikes or expiries produce unstable SVI fits?**
  Short-dated expiries (`16-Oct-26`, `7d`) and partially exported chains (`30-Nov-26` at `16:31` and `31-Mar-27` at `15:52`) produce the highest unpenalized parameter instability because SVI's five parameters $(a, b, \rho, m, \sigma)$ become locally collinear when one wing is missing or dominated by wide bid-ask noise.

* **Q4. Does the unpenalized SVI fit jump too much between snapshots?**
  Yes. Under unpenalized calibration ($\lambda = 0, \eta = 0$), cumulative parameter jumping across the 3 snapshots reaches $\|\Delta\theta\|_2 = 1.1901$ (and `1.8450` under bid-ask penalization alone), even though the underlying S&P 500 index moved by only $\sim 8$ points over the 39-minute window.

* **Q5. Does ridge penalisation make parameter paths smoother?**
  Yes. Introducing $\lambda = 5 \times 10^{-4}$ reduces cumulative parameter jumping by **88.04%** (from `1.1901` down to `0.1424`) vs. unpenalized fitting and by **92.28%** vs. bid-ask-only fitting, keeping parameter trajectories nearly flat across `15:52`, `16:14`, and `16:31`.

* **Q6. Does the bid-ask penalty reduce unrealistic fitted volatilities?**
  Yes. Setting $\eta = 25$ reduces mean bid-ask violation magnitude by **13.48%** (from `3.81 bps` to `3.30 bps`) and prevents the fitted curve from drifting outside the wide bid-ask corridor in the short-dated wings.

* **Q7. How large can the ridge penalty ($\lambda$) be before the smile fit becomes poor?**
  Our sensitivity grid shows that $\lambda \in [10^{-4}, 10^{-3}]$ is the optimal regime (mean RMSE $= 9.75$ to $10.01\text{ bps}$). When $\lambda$ is raised to $\ge 5 \times 10^{-3}$ (with $\eta = 0$), over-smoothing locks parameters to their `15:52` initial values and prevents adaptation when full chains appear at `16:14`, inflating mean RMSE to `13.44 bps`.

* **Q8. How large can the bid-ask penalty ($\eta$) be before the fit becomes too rigid?**
  Values of $\eta \in [5, 25]$ balance mid-market accuracy and bid-ask compliance. When $\eta \ge 100$ without ridge regularization, the optimizer chases discrete $\$0.05 / \$0.10$ tick boundaries in the wings, increasing mid-volatility RMSE and causing $6.6\times$ larger parameter jumps.

* **Q9. Are short-dated options harder to fit than long-dated options?**
  Yes. Full-chain calibration RMSE on the `7d` expiry averages `24.71 bps` (`21.62` to `27.69 bps`), compared to `5.42–9.52 bps` on the `52d–356d` expiries. Short-dated options exhibit sharp local kurtosis near ATM and steep crash-risk tails that exceed the curvature flexibility of a 5-parameter hyperbola.

* **Q10. Does the fitted SVI surface capture the SPX volatility skew?**
  Yes. Across all 15 slices, SVI achieves $R^2$ between `0.9994` and `0.9999` (mean $R^2 = 0.9998$), accurately capturing both the steep negative put skew ($\rho \in [-0.50, -0.34]$ on `7d`, `83d`, and `173d`) and the convex smile vertex above the forward price.

* **Q11. Are residuals larger for deep out-of-the-money options?**
  Yes. While near-ATM residuals remain within $\pm 8\text{ bps}$ on medium/long-dated options, deep OTM put wings ($k < -0.35$) and extreme short-dated call wings ($k > 0.04$) exhibit residuals of `25–120 bps` where vega approaches zero and market quotes become discrete.

* **Q12. Do parameters evolve smoothly during calm market periods vs. volatile periods?**
  During the observed 39-minute window on 09 October 2026, the S&P 500 experienced a calm intraday grind ($+0.10\%$ from `7,788` to `7,796`). Once microstructure collinearity is removed via ridge regularization, true underlying SVI parameters evolve with near-zero drift ($\|\Delta\theta\|_2 < 0.01$ per snapshot on complete chains), whereas sharp market sell-offs would induce genuine structural shifts in level $a$ and skew $\rho$.

* **Q13. Is the fitted surface visually smooth across strikes, expiries, and time?**
  Yes. As confirmed by the 3D surface plot and static arbitrage diagnostics, the calibrated surface is $C^\infty$ smooth in log-moneyness $k$, strictly monotonic in total variance across maturity $T$, and satisfies $g(k) \ge +0.0322 > 0$ everywhere.