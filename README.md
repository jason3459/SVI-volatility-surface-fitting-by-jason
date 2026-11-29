# SVI Implied Volatility Surface Calibration on Bloomberg `.SPX` Options

**Put-Call Parity Forward Inference, Bid-Ask Microstructure Penalization, Temporal Ridge Regularization, and Static No-Arbitrage Verification**

* **Author:** Youze Li — Department of Pure Mathematics and Mathematical Statistics, Faculty of Mathematics, University of Cambridge
* **Data Source:** Bloomberg Terminal (`.SPX` S&P 500 Index Options via `OMON` Monitor, 09 October 2026)
* **Dataset Coverage:** 15 Raw `OMON` CSV Exports (`6,369` Raw Rows $\rightarrow$ `5,688` Cleaned Out-of-the-Money Quotes) across 3 Intraday Snapshots (`15:52`, `16:14`, `16:31`) and 5 Maturities (`7d`, `52d`, `83d`, `173d`, `356d`)
* **Dependencies:** `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`

---

## Abstract

This repository investigates the empirical calibration and dynamic stability of Gatheral's raw Stochastic Volatility Inspired (SVI) parameterization fitted to intraday S&P 500 (`.SPX`) index option chains exported directly from the Bloomberg Terminal via the `OMON` monitor on 09 October 2026. Across three afternoon snapshots (`15:52`, `16:14`, and `16:31`) and five maturities spanning `7` to `356` days to expiration (`15` raw files comprising `6,369` strike rows), terminal exports exhibit substantial missing values in pre-computed implied volatilities as well as two partial chain truncations. Rather than relying on vendor-supplied Greeks or external spot series, contemporaneous forward levels $F_t(T)$ and spot levels $S_t$ are recovered directly from near-the-money option pairs via Put-Call Parity, and European Black-76 pricing equations are inverted numerically via Brent's method to obtain `5,688` clean out-of-the-money (OTM) bid, mid, and ask implied volatilities. When calibrated independently by unpenalized least squares, structural collinearity among the five SVI parameters $(a, b, \rho, m, \sigma)$ produces pronounced inter-snapshot parameter jumps (cumulative $L_2$ jump norm of `1.1901`, rising to `1.8450` under bid-ask penalization alone) despite the underlying index drifting by only roughly `8` points. Augmenting the mid-market objective with a quadratic bid-ask corridor penalty ($\eta = 25$) and a temporal ridge penalty against the preceding snapshot ($\lambda = 5 \times 10^{-4}$) reduces cumulative parameter jumping by **88.04%** (to `0.1424`), lowers mean bid-ask violations by **13.48%** (from `3.81 bps` to `3.30 bps`), improves mean mid-IV RMSE from `11.53 bps` to `9.99 bps` (mean $R^2 = 0.9998$), and preserves strict calendar monotonicity, positive Gatheral-Jacquier butterfly density ($\min g(k) = +0.0322$), and Roger Lee wing-slope bounds across all 15 slices.

---

## Repository Structure & Quickstart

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

### Installation & Running the Pipeline

```bash
pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn
python code/svi_bloomberg_project.py
```

---

## 1. Introduction and Empirical Findings

Fitting parametric implied volatility surfaces to live index option quotes requires balancing two competing objectives: fidelity to observed mid-market prices across moneyness and maturity, and stability of the fitted parameter vector as quotes refresh through time. In production desks and empirical studies alike, raw option chain snapshots suffer from discrete tick sizes, wide bid-ask spreads in deep out-of-the-money wings, incomplete analytical fields during rapid terminal exports, and occasional chain truncations. Under standard nonlinear least squares, these microstructure imperfections interact with the near-collinearity of the SVI hyperbola parameters—particularly between the vertical shift $a$, the wing slope scale $b$, and the vertex curvature $\sigma$—causing calibrated parameters to oscillate erratically between consecutive intraday timestamps even when the underlying index is quiescent.

To examine this trade-off systematically, `15` raw `.SPX` option chain files were collected from the Bloomberg Terminal `OMON` screen on 09 October 2026 at three intraday timestamps (`15:52`, `16:14`, and `16:31`) across five listed maturities: `16-Oct-26` (`7d`), `30-Nov-26` (`52d`), `31-Dec-26` (`83d`), `31-Mar-27` (`173d`), and `30-Sep-27` (`356d`). The empirical investigation establishes four main findings:

1. **Numerical Black-76 Inversion Resolves Incomplete Terminal Exports:** In the `15:52` snapshot, over `85%` of the pre-populated implied volatility fields (`IVM`, `IVB`, `IVA`) on the 52-day and 83-day maturities were blank because Bloomberg had not finished populating analytical Greeks at the moment of export, whereas raw Bid and Ask option prices were `100%` populated. Inverting Black-76 via Brent's root-finding algorithm recovers all `5,688` liquid OTM bid, mid, and ask implied volatilities to sub-basis-point precision.
2. **Implied Volatility vs. Total Variance Calibration Spaces:** Calibrating directly in implied volatility space (`fit_target='iv'`) slightly outperforms total implied variance space (`fit_target='total_variance'`, normalized by $1/T^2$) when evaluated on basis-point volatility accuracy. Both formulations achieve an average coefficient of determination of $R^2 = 0.9998$ across the 15 slices, while IV-space calibration achieves a lower mean mid-IV RMSE (`9.99 bps` versus `10.13 bps`) and tighter adherence to the bid-ask spread corridor (`3.30 bps` versus `3.87 bps` mean violation).
3. **Temporal Ridge Regularization Suppresses Parameter Instability:** Under unpenalized least squares ($\lambda = 0, \eta = 0$), cumulative $L_2$ parameter jumping across consecutive snapshots reaches `1.1901`, and introducing a bid-ask violation penalty alone ($\lambda = 0, \eta = 25$) worsens jump instability to `1.8450` because the optimizer chases discrete tick boundaries in the wings. Combining the bid-ask penalty ($\eta = 25$) with a moderate temporal ridge penalty ($\lambda = 5 \times 10^{-4}$) reduces cumulative parameter jumping by **88.04%** to `0.1424`, decreases mean bid-ask violations by **13.48%** (from `3.81 bps` to `3.30 bps`), and lowers mean mid-IV RMSE from `11.53 bps` to `9.99 bps`.
4. **Exact Static No-Arbitrage Compliance:** Total implied variance $w(k, T)$ increases monotonically with maturity $T$ at every log-moneyness level $k$ (ruling out calendar spread arbitrage), the Gatheral-Jacquier (2014) risk-neutral density proxy remains strictly positive across all slices ($\min g(k) = +0.0322 > 0$, ruling out butterfly arbitrage), and Roger Lee's (2004) asymptotic wing-slope bound $b(1 + |\rho|) \le 2$ holds with a maximum observed value of `0.3341`.

---

## 2. Data Provenance, Forward Inference, and Microstructure Filtering

### 2.1 Bloomberg Terminal `OMON` Dataset Structure

Each of the 15 exported CSV files stores call quotes in columns 1–10 (`C_Strike`, `C_Ticker`, `C_Bid`, `C_Ask`, `C_IVM`, `C_Volm`, `C_Mid`, `C_IVB`, `C_IVA`, `C_DM`) and corresponding put quotes in columns 11–20, preceded by three header lines. Line 1 records the export timestamp string, while Line 3 encodes the expiration date, days to expiration (DTE), contract multiplier (`CSize 100`), implied continuous dividend yield (`IDiv = q`), and risk-free interest rate (`R = r`). Two files—`31-Mar-27` at `15:52` and `30-Nov-26` at `16:31`—contain only `20` raw strike rows due to terminal export truncation, providing a natural stress test for cross-snapshot regularization when one wing of the smile is unobserved.

| Folder | Source CSV File Name | Header Export String | Snapshot Time | Expiry | DTE | Raw | Clean | Spot $S_0$ | Fwd $F$ | $r$ (%) | $q$ (%) |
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

### 2.2 Put-Call Parity Forward Inference and Black-76 Volatility Inversion

Because raw `OMON` CSV exports do not include an explicit column for the contemporaneous S&P 500 cash index $S_t$, forward prices $F_t(T)$ are inferred internally from the option chain itself. For each file, liquid strike rows where both call and put bids exceed $\$0.50$ are ranked by $|C_{\text{mid}}(K) - P_{\text{mid}}(K)|$ to isolate up to 25 strikes closest to at-the-money, and the median implied forward across those strikes is computed via Put-Call Parity with annualized maturity $T = \text{DTE} / 365$:

$$
F_t(T) = \operatorname{median}_{K \text{ near ATM}} \Big[ K + e^{rT} \big(C_{\text{mid}}(K) - P_{\text{mid}}(K)\big) \Big], \qquad S_t = F_t(T) e^{-(r - q)T}
$$

Using the median over near-ATM pairs eliminates sensitivity to discrete tick rounding at any single strike. Across the 39-minute observation window, the recovered index level rises gradually from $S_t \approx 7,788$ at `15:52` to `7,794` at `16:14` and `7,796` at `16:31`. Given $F_t(T)$, we define forward moneyness $M = K / F_t(T)$ and log-moneyness $k = \ln(K / F_t(T))$, and invert the European Black-76 formula numerically via Brent's method (`scipy.optimize.brentq`) on $\sigma \in [10^{-4}, 3.0]$ with tolerance $10^{-6}$ for every Bid, $\text{Mid} = (\text{Bid} + \text{Ask})/2$, and Ask quote:

$$
C_{\text{B76}}(F, K, T, r, \sigma) = e^{-rT} \big[ F\,\Phi(d_1) - K\,\Phi(d_2) \big], \qquad d_{1,2} = \frac{\ln(F/K) \pm \tfrac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}
$$

Where numerical root-finding succeeds, the recovered implied volatilities match populated Bloomberg terminal cells to within a fraction of a basis point while completely filling the missing `15:52` cells.

### 2.3 Four-Stage Liquidity and Domain Filtering

Before surface calibration, raw chains pass through four deterministic microstructure filters:

1. **Out-of-the-Money (OTM) Selection:** In-the-money contracts carry substantial intrinsic value, wider dollar spreads, and lower relative vega sensitivity. Retaining OTM puts for $K < F_t(T)$ and OTM calls for $K \ge F_t(T)$ produces a single continuous smile across $k = 0$.
2. **Minimum Bid and Crossed-Market Screening:** Quotes with missing prices, $\text{Bid} \le \$0.05$ (such as deep OTM puts on `16-Oct-26` quoted at $\$0.00$ bid / $\$0.05$ ask), or $\text{Ask} \le \text{Bid}$ are excluded.
3. **Relative Spread and Intrinsic Bound Checks:** Stale or wide quotes with relative spread $(\text{Ask} - \text{Bid}) / \text{Mid} > 60\%$, prices below discounted intrinsic value $e^{-rT} \max(\pm(F - K), 0) + 10^{-5}$, or inverted volatilities outside $\sigma_{\text{mid}} \in [0.03, 1.50]$ with $\sigma_{\text{ask}} > \sigma_{\text{bid}}$ are removed.
4. **Log-Moneyness Windowing:** Restricting log-moneyness to $k \in [-0.55, +0.25]$ removes extreme deep-wing quotes with negligible vega, retaining `5,688` clean OTM quotes across the 15 slices.

---

## 3. Mathematical Formulation and Arbitrage Criteria

### 3.1 Raw SVI Parameterization

Following Gatheral (2004), for fixed maturity $T$ and log-moneyness $k = \ln(K / F)$, the raw SVI model parameterizes total implied variance $w(k; \theta) = \sigma_{\text{imp}}^2(k) T$ as a five-parameter hyperbola:

$$
w(k; \theta) = a + b \left[ \rho(k - m) + \sqrt{(k - m)^2 + \sigma^2} \right], \qquad \theta = (a, b, \rho, m, \sigma)
$$

Geometrically, $a \in \mathbb{R}$ shifts the overall variance level vertically; $b \ge 0$ scales the angle between the left and right wing asymptotes, whose slopes approach $b(\rho - 1)$ as $k \to -\infty$ and $b(\rho + 1)$ as $k \to +\infty$; $\rho \in (-1, 1)$ rotates the hyperbola to capture equity index skew ($\rho < 0$ steepens the downside put wing); $m \in \mathbb{R}$ translates the vertex horizontally; and $\sigma > 0$ governs vertex smoothness and at-the-money curvature.

### 3.2 Regularized Calibration Objective

To calibrate $\theta_t$ across sequential timestamps $t = 1, \dots, S$ for a given expiry without overfitting discrete bid-ask noise or inducing spurious parameter jumps, `fit_svi_surface()` minimizes a three-component objective function:

$$
\mathcal{L}(\theta_t) = \frac{1}{N_t}\sum_{i=1}^{N_t} \big(\hat{y}_i(\theta_t) - y_{i,\text{mid}}\big)^2 + \frac{\eta}{N_t}\sum_{i=1}^{N_t} \Big[ \max(0, y_{i,\text{bid}} - \hat{y}_i)^2 + \max(0, \hat{y}_i - y_{i,\text{ask}})^2 \Big] + \lambda \|\theta_t - \theta_{t-1}\|_2^2
$$

* **First Term (Mid-Market Fidelity):** Measures mean squared discrepancy against mid-market observations.
* **Second Term (Bid-Ask Corridor Penalty):** Applies a one-sided quadratic penalty with weight $\eta \ge 0$ whenever the fitted curve steps outside the market bid-ask interval $[y_{i,\text{bid}}, y_{i,\text{ask}}]$.
* **Third Term (Temporal Ridge Penalty):** Applies an $L_2$ ridge penalty with weight $\lambda \ge 0$ relative to the calibrated parameter vector $\theta_{t-1}$ from the immediately preceding snapshot of the same maturity (with $\lambda = 0$ on the initial `15:52` snapshot).

In implied volatility mode (`fit_target='iv'`), $\hat{y}_i = \sqrt{w(k_i; \theta_t)/T}$ is compared against $(\sigma_{i,\text{bid}}, \sigma_{i,\text{mid}}, \sigma_{i,\text{ask}})$. In total variance mode (`fit_target='total_variance'`), $\hat{y}_i = w(k_i; \theta_t)$ is compared against $w_i = \sigma_i^2 T$ with the first two terms scaled by $1/T^2$ so that $(\lambda, \eta)$ remain dimensionally consistent across short and long maturities. Minimization is carried out via bounded `L-BFGS-B` over $a \in [-0.5, 1.5]$, $b \in [10^{-5}, 2.0]$, $\rho \in [-0.999, 0.999]$, $m \in [-0.5, 0.5]$, and $\sigma \in [10^{-3}, 1.0]$, supplemented by a quadratic barrier against negative variance.

### 3.3 Static No-Arbitrage Conditions

To ensure that calibrated surfaces admit no static arbitrage, three analytical conditions are evaluated after optimization:

1. **Calendar Spread No-Arbitrage:** Total implied variance at fixed log-moneyness must be non-decreasing in maturity:
   $$\frac{\partial w(k, T)}{\partial T} \ge 0$$
2. **Roger Lee's (2004) Moment Bound:** Asymptotic variance slopes must not exceed `2` in magnitude:
   $$b(1 + |\rho|) \le 2$$
3. **Gatheral and Jacquier's (2014) Butterfly Condition:** Absence of static butterfly arbitrage is equivalent to non-negativity of the risk-neutral density function $g(k) \ge 0$ for all $k$:
   $$g(k) = \left( 1 - \frac{k\,w'(k)}{2\,w(k)} \right)^2 - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{1}{2}\,w''(k) \ge 0$$
   where $w'(k) = b\left[\rho + \frac{k - m}{\sqrt{(k - m)^2 + \sigma^2}}\right]$ and $w''(k) = \frac{b\,\sigma^2}{\left((k - m)^2 + \sigma^2\right)^{3/2}}$ are the analytical first and second derivatives of the SVI smile.

---

## 4. Empirical Calibration Results and Surface Diagnostics

### 4.1 Calibrated Parameters, Goodness-of-Fit, and Arbitrage Metrics

The table below reports the calibrated SVI parameter vectors $(a, b, \rho, m, \sigma)$, mid-IV root-mean-square error (`RMSE` in bps), coefficient of determination ($R^2$), mean bid-ask violation (`Viol` in bps), minimum Gatheral-Jacquier butterfly density $\min g(k)$ evaluated across each slice's strike grid, Roger Lee wing-slope statistic $b(1 + |\rho|)$, and consecutive snapshot parameter jump norm $\|\Delta\theta\|_2 = \|\theta_t - \theta_{t-1}\|_2$ for the baseline regularized model ($\lambda = 5 \times 10^{-4}$, $\eta = 25$, `fit_target='iv'`).

| Expiry | DTE | Snap | $N$ | $a$ | $b$ | $\rho$ | $m$ | $\sigma$ | RMSE | $R^2$ | Viol | Min $g(k)$ | Lee | $\|\Delta\theta\|_2$ |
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

### 4.2 Smile Geometry, Temporal Stability, and Arbitrage Behavior

Across all 15 slices, the fitted SVI smiles track market mid-implied volatilities closely while remaining inside the bid-ask corridor over nearly the entire strike range, achieving $R^2$ values between `0.9994` and `0.9999`. On full chains of `304` to `500` strikes, mid-IV RMSE sits between `5.42 bps` and `9.52 bps` for the `52d` through `356d` maturities, rising to `21.62–27.69 bps` on the ultra-short `7d` expiry where sharp local curvature near the forward price and steep downside jump tails test the flexibility of a five-parameter hyperbola.

Comparing parameter paths across `15:52` $\rightarrow$ `16:14` $\rightarrow$ `16:31` highlights why temporal regularization is essential in live calibration. Without ridge penalization ($\lambda = 0$), offsetting changes in $a$, $b$, and $\sigma$ produce nearly identical smile shapes over a finite strike window, causing parameters on `31-Dec-26` and `16-Oct-26` to lurch at `16:14` and snap back at `16:31`. The effect is most acute on the truncated `30-Nov-26` (`52d`) export at `16:31`, where only `13` deep OTM put strikes remain: deprived of right-wing call observations, the unpenalized optimizer rotates the skew parameter $\rho$ violently from `+0.05` to `-0.50`. Under ridge regularization ($\lambda = 5 \times 10^{-4}$), the anchor from `16:14` holds $\rho$ steady at `+0.0508` with a negligible parameter jump of $\|\Delta\theta\|_2 = 0.0032$. Conversely, on `31-Mar-27` (`173d`), where the initial `15:52` file contains only `20` strikes and expands to `500` strikes at `16:14`, the penalty is sufficiently gentle to allow a smooth structural update ($\|\Delta\theta\|_2 = 0.1126$) once full-wing data arrives, followed by near-zero drift (`0.0074`) at `16:31`.

Static no-arbitrage checks confirm that the resulting surface is well-behaved across both strike and maturity dimensions. Total variance curves $w(k, T)$ stack cleanly in ascending order of DTE without crossing anywhere on $k \in [-0.45, 0.20]$, verifying zero calendar arbitrage. Simultaneously, the Gatheral-Jacquier butterfly density $g(k)$ remains strictly positive across every expiry and timestamp, attaining its global minimum of `+0.0322` on the `7d` expiry at `16:31`, while Roger Lee's wing-slope statistic peaks at `0.3341` on the `356d` slice—well below the theoretical ceiling of `2.0`.

---

## 5. Hyperparameter Sensitivity Analysis ($\lambda$ vs. $\eta$)

To assess sensitivity to the regularization weights and target space, we evaluate a 24-configuration grid spanning $\lambda_{\text{ridge}} \in \{0, 10^{-4}, 5 \times 10^{-4}, 10^{-3}, 5 \times 10^{-3}\}$ and $\eta_{\text{bid\_ask}} \in \{0, 5, 25, 100\}$ in implied volatility space, alongside four benchmark configurations in normalized total variance space.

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

Two practical patterns emerge from the sensitivity grid:

* **Optimal Regularization Plateau in IV Space:** Ridge weights in the range $\lambda \in [10^{-4}, 10^{-3}]$ paired with bid-ask penalties $\eta \in [5, 25]$ form a broad, stable plateau where mean RMSE remains between `9.75 bps` and `10.01 bps` and total parameter jumping drops by roughly an order of magnitude relative to $\lambda = 0$. Pushing $\lambda$ to $5 \times 10^{-3}$ without bid-ask guidance over-damps adaptation when full chains replace truncated exports, raising mean RMSE to `13.44 bps`; conversely, pushing $\eta$ to `100` without ridge damping forces the optimizer to chase discrete $\$0.05/\$0.10$ tick boundaries in the far wings.
* **Sensitivity of Total-Variance Calibration to Wing Weighting:** In total variance space without bid-ask penalization ($\eta = 0$), dividing squared variance residuals by $T^2$ places heavy weight on very small short-dated variances and admits local negative-variance troughs during optimization, degrading mean IV RMSE to `217.15 bps` and producing negative butterfly density ($\min g(k) = -0.0556$). Once bid-ask penalization ($\eta = 25$) is activated, total variance calibration recovers full accuracy (mean RMSE $= 10.13\text{ bps}$, $\min g(k) = +0.0294$).

---

## 6. Further Empirical Inquiry and Microstructure Observations

Beyond headline calibration metrics, examining the cross-sectional and intraday behavior of the `.SPX` option chains clarifies several practical aspects of empirical volatility modeling:

* **Data Completeness and Terminal Export Artifacts:** Raw Bloomberg `OMON` exports exhibit three recurring operational imperfections: incomplete analytical Greek population during rapid exports (over `85%` missing `IVM`/`IVB`/`IVA` cells on the `52d` and `83d` maturities at `15:52` despite complete Bid/Ask price quotes), zero-bid deep OTM puts ($\$0.00$ bid / $\$0.05$ ask) on near-term expiries, and occasional 20-row chain truncations (`31-Mar-27` at `15:52` and `30-Nov-26` at `16:31`). Numerical Black-76 inversion combined with the four-stage OTM liquidity filter resolves these artifacts cleanly, yielding `5,688` reliable quotes.
* **Term Structure and Moneyness Dependence of Bid-Ask Spreads:** Because Black-Scholes vega scales proportionally to $\sqrt{T} \times \varphi(d_1)$, fixed dollar tick increments translate into substantially wider implied volatility spreads at short maturities and deep wings. On the `7d` expiry, the median implied volatility bid-ask spread is `40.28 bps` and exceeds `150 bps` for deep OTM puts ($k < -0.15$), whereas longer maturities maintain tight near-ATM median spreads of `6.41 bps` (`52d`), `4.53 bps` (`83d`), `3.90 bps` (`173d`), and `3.63 bps` (`356d`), widening to `20–40 bps` only in the outer wings.
* **Sources of Unpenalized Parameter Instability:** Short-dated expiries (`16-Oct-26`, `7d`) and partially exported chains (`30-Nov-26` at `16:31` and `31-Mar-27` at `15:52`) exhibit the largest unpenalized parameter jumps because the five SVI parameters become locally collinear whenever one wing is truncated or dominated by wide bid-ask noise. Under unpenalized fitting, cumulative parameter jumping reaches $\|\Delta\theta\|_2 = 1.1901$ (and `1.8450` under bid-ask penalization alone) even though the S&P 500 moved by only $\sim 8$ points over the 39-minute period.
* **Effect of Ridge and Bid-Ask Regularization on Smile Fidelity:** Introducing $\lambda = 5 \times 10^{-4}$ reduces cumulative parameter jumping by **88.04%** (to `0.1424`) relative to unpenalized calibration and by **92.28%** relative to bid-ask-only calibration, keeping parameter paths nearly flat across `15:52`, `16:14`, and `16:31`. Simultaneously, setting $\eta = 25$ reduces mean bid-ask violation magnitude by **13.48%** (from `3.81 bps` to `3.30 bps`) and prevents the fitted curve from drifting outside wide short-dated wing corridors.
* **Maturity and Wing Dependence of Calibration Residuals:** Short-dated options are systematically harder to fit than medium- and long-dated options: full-chain RMSE on the `7d` maturity averages `24.71 bps` (`21.62` to `27.69 bps`), compared with `5.42–9.52 bps` across the `52d–356d` maturities, reflecting sharp near-ATM kurtosis and crash-risk tails that exceed the curvature flexibility of a single hyperbola. Across all maturities, near-ATM residuals remain within $\pm 8\text{ bps}$ on medium/long tenors, whereas deep OTM put wings ($k < -0.35$) and extreme short-dated call wings ($k > 0.04$) display residuals of `25–120 bps` where vega approaches zero and quotes move in discrete $\$0.05/\$0.10$ ticks.
* **Skew Capture, Regime Behavior, and Surface Smoothness:** Despite short-dated wing discreteness, SVI captures the equity index volatility skew accurately across all 15 slices ($R^2$ between `0.9994` and `0.9999`, mean `0.9998`), recovering pronounced negative skew ($\rho \in [-0.50, -0.34]$ on `7d`, `83d`, and `173d`) alongside a convex smile minimum above the forward. During this calm intraday grind ($+0.10\%$ from `7,788` to `7,796`), regularized parameter drift remains below $\|\Delta\theta\|_2 < 0.01$ per snapshot on complete chains—whereas an abrupt market sell-off would induce genuine structural shifts in level $a$ and skew $\rho$—producing a surface that is $C^\infty$ smooth in log-moneyness $k$, strictly monotonic in total variance across maturity $T$, and free of static butterfly arbitrage ($g(k) \ge +0.0322 > 0$) everywhere.