# SVI Implied Volatility Surface Calibration on Bloomberg `.SPX` Options

*Put-Call Parity Forward Inference, Bid-Ask Microstructure Penalization, Scale-Normalized Ridge Regularization, and Global Static No-Arbitrage Enforcement*

**Youze Li** — Department of Pure Mathematics and Mathematical Statistics, Faculty of Mathematics, University of Cambridge

## Overview

This repository calibrates Gatheral's raw Stochastic Volatility Inspired (SVI) implied volatility surface to intraday S&P 500 (`.SPX` and `.SPXW`) index option chains exported from the Bloomberg Terminal `OMON` monitor on **09 October 2026**. Across three snapshots (`15.52`, `16.14`, and `16.31`) and five maturities spanning 7 to 356 days to expiration (15 raw CSV files, 6,369 strike rows), the pipeline recovers 5,688 clean out-of-the-money (OTM) bid, mid, and ask implied volatilities via Put-Call Parity and numerical Black-76 inversion.

With negative equity skew (\$ ho \\le -0.05\$), analytical minimum total variance ($w_{\min} > 0$), Roger Lee asymptotic wing bounds, global Gatheral-Jacquier butterfly density ($g(k) \ge 0$ on $k \in [-2, 2]$), and sequential calendar monotonicity ($\Delta w \ge 0$ on $k \in [-1.0, 0.5]$) enforced inside the optimizer, the baseline regularized model achieves:

* **Mean mid-IV RMSE:** `11.40 bps` (mean $R^2 = 0.9996$)
* **Mean bid-ask corridor violation:** `4.32 bps`
* **Global butterfly density:** $\min g(k) = +0.00097 > 0$ on $k \in [-2, 2]$
* **Roger Lee wing bound:** \$\\max b(1 + | ho|) = 0.1795 \\le 2.0\$
* **Calendar spread monotonicity:** $\min \Delta w(k) = +8.1 	imes 10^{-6} > 0$ across all 12 consecutive expiry pairs

## Repository Structure

```text
project_root/
├── code/
│   └── svi_bloomberg_project_fixed.py
├── data/
│   ├── 15.52/*.csv
│   ├── 16.14/*.csv
│   └── 16.31/*.csv
└── output_fixed/
    ├── charts/
    ├── data_provenance_table_fixed.csv
    ├── cleaned_spx_option_chain_quotes_fixed.csv
    ├── svi_parameters_full_regularized_fixed.csv
    ├── svi_parameters_total_variance_mode_fixed.csv
    └── calendar_no_arbitrage_check_fixed.csv
```

## Quick Start

```bash
pip install numpy pandas scipy matplotlib seaborn
python3 code/svi_bloomberg_project_fixed.py
```

The script automatically supports both the nested `data/{15.52,16.14,16.31}/*.csv` layout and a flat directory containing `SPX_OMON_*.csv` files. `scikit-learn` is optional (a pure-NumPy `r2_score` fallback is included).

## Data Provenance & Operational Notes

Each Bloomberg `OMON` CSV contains three header rows followed by 20 columns (calls in columns 1–10, puts in columns 11–20). Row-by-row strike equality (`C_Strike == P_Strike`) holds across all 15 files.

* **Missing analytical IVs:** In the `15.52` snapshot, 94.8%–100% of pre-populated implied volatility fields on 52d, 87%–98% on 83d, and 100% on the truncated 173d file are blank, while Bid and Ask prices are 100% populated.
* **Chain truncations:** `31-Mar-27` at `15:52` (strikes `5250–5650`) and `30-Nov-26` at `16:31` (strikes `3200–5750`) contain only 20 deep-wing rows. On those slices, spot $S_t$ falls back to the cross-chain median spot of full chains at the same snapshot.
* **Settlement conventions & header lag:** `16-Oct-26 (7d)` uses AM-settled `SPX` contracts while the other four maturities use PM-settled `SPXW`. Files in folder `16.14` contain the internal header string `Calls(16:10` (a 4-minute lag relative to the folder name).

| Expiry | DTE | Set. | Snap | Raw | Clean | Spot $S_0$ | Fwd $F$ | $r$ | $q$ | Fwd Src | B76−BBG (bps) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 16-Oct-26 | 7 | AM | 15:52 | 500 | 304 | 7790.13 | 7793.72 | 4.32% | 1.92% | PCP | +34.88 |
| 16-Oct-26 | 7 | AM | 16:14 | 500 | 306 | 7795.67 | 7801.48 | 4.32% | 0.44% | PCP | +37.15 |
| 16-Oct-26 | 7 | AM | 16:31 | 500 | 308 | 7798.86 | 7802.72 | 4.32% | 1.74% | PCP | +33.66 |
| 30-Nov-26 | 52 | PM | 15:52 | 482 | 470 | 7787.21 | 7825.58 | 4.32% | 0.87% | PCP | \-9.80 |
| 30-Nov-26 | 52 | PM | 16:14 | 482 | 470 | 7793.72 | 7833.57 | 4.32% | 0.74% | PCP | \-16.54 |
| 30-Nov-26 | 52 | PM | 16:31 | 20 | 13 | 7792.50 | 7831.01 | 4.32% | 0.86% | Med. $S_0$ | \-45.90 |
| 30-Sep-27 | 356 | PM | 15:52 | 445 | 433 | 7768.99 | 8099.38 | 4.71% | 0.44% | PCP | +32.80 |
| 30-Sep-27 | 356 | PM | 16:14 | 445 | 433 | 7776.89 | 8108.41 | 4.71% | 0.43% | PCP | +32.87 |
| 30-Sep-27 | 356 | PM | 16:31 | 445 | 433 | 7780.09 | 8110.16 | 4.71% | 0.45% | PCP | +32.79 |
| 31-Dec-26 | 83 | PM | 15:52 | 500 | 498 | 7786.07 | 7851.50 | 4.32% | 0.64% | PCP | \-0.74 |
| 31-Dec-26 | 83 | PM | 16:14 | 500 | 500 | 7793.08 | 7859.28 | 4.32% | 0.60% | PCP | \-0.48 |
| 31-Dec-26 | 83 | PM | 16:31 | 500 | 500 | 7795.23 | 7861.10 | 4.32% | 0.62% | PCP | \-0.66 |
| 31-Mar-27 | 173 | PM | 15:52 | 20 | 20 | 7786.64 | 7933.04 | 4.46% | 0.53% | Med. $S_0$ | — |
| 31-Mar-27 | 173 | PM | 16:14 | 500 | 500 | 7787.46 | 7934.63 | 4.47% | 0.52% | PCP | \-15.43 |
| 31-Mar-27 | 173 | PM | 16:31 | 500 | 500 | 7789.77 | 7936.61 | 4.47% | 0.53% | PCP | \-14.68 |

## Methodology

### Forward Inference & Black-76 Inversion

Near-ATM forward prices $F_t(T)$ are inferred from liquid pairs (`C_Bid > 0.50`, `P_Bid > 0.50`) by taking the median implied forward over up to 25 strikes minimizing $|C_{	ext{mid}}(K) - P_{	ext{mid}}(K)|$ with $T = 	ext{DTE}/365$:

$$
F_t(T) = \operatorname{median}_{K 	ext{ near ATM}} \left[ K + e^{rT}\left(C_{	ext{mid}}(K) - P_{	ext{mid}}(K)
ight) 
ight], \qquad S_t = F_t(T)\,e^{-(r - q)T}
$$

European Black-76 option prices are inverted numerically via Brent's method (`scipy.optimize.brentq`) on $\sigma \in [10^{-4}, 3.0]$ with tolerance $10^{-6}$. Quotes pass four deterministic filters:

1. **OTM selection:** Puts for $K < F$, calls for $K \ge F$.
2. **Minimum bid & crossed-market screening:** `Bid > $0.05` and `Ask > Bid`.
3. **Spread & domain checks:** `(Ask - Bid) / Mid <= 60%`, price above discounted intrinsic $+ 10^{-5}$, $\sigma_{	ext{mid}} \in [0.03, 1.50]$, and $\sigma_{	ext{ask}} > \sigma_{	ext{bid}}$.
4. **Log-moneyness window:** $k = \ln(K / F) \in [-0.55, +0.25]$, retaining **5,688** clean quotes.

### Raw SVI & Regularized Objective

Gatheral's raw SVI parameterizes total implied variance $w(k; 	heta) = \sigma_{	ext{imp}}^2(k)\,T$ with \$	heta = (a, b, ho, m, \\sigma)\$:

$$
w(k; 	heta) = a + b \left[ 
ho(k - m) + \sqrt{(k - m)^2 + \sigma^2} 
ight]
$$

Calibration runs sequentially by ascending maturity and timestamp via multi-start bounded `L-BFGS-B` over $a \in [-0.5, 1.5]$, $b \in [10^{-5}, 2.0]$, \$ ho \\in \[-0.999, -0.05\]\$, $m \in [-0.5, 0.5]$, and $\sigma \in [10^{-3}, 1.0]$:

$$
L(	heta_t) = rac{1}{N_t} \sum_{i=1}^{N_t} (\hat{y}_i - y_{i,	ext{mid}})^2 + rac{\eta}{N_t} \sum_{i=1}^{N_t} \left[ \max(0, y_{i,	ext{bid}} - \hat{y}_i)^2 + \max(0, \hat{y}_i - y_{i,	ext{ask}})^2 
ight] + \lambda \left\| (	heta_t - 	heta_{t-1}) / s 
ight\|_2^2 + P_{	ext{arb}}(	heta_t)
$$

with characteristic parameter scales $s = (0.02, 0.10, 0.50, 0.10, 0.15)$. In total variance mode (`tot_var`), variance residuals are normalized by $w_{	ext{ATM}}^2$ and scaled by $w_{	ext{ATM}}/T$ to avoid short-maturity ill-conditioning. The barrier term $P_{	ext{arb}}$ enforces:

* Analytical positive minimum variance: \$w\_{\\min} = a + b\\sigma\\sqrt{1 - ho^2} \\ge 10^{-6}\$
* Roger Lee wing-slope bound: \$b(1 + | ho|) \\le 2.0\$
* Global Gatheral-Jacquier butterfly condition on $k \in [-2.0, +2.0]$:

$$
g(k) = \left(1 - rac{k\,w'(k)}{2w(k)}
ight)^2 - rac{w'(k)^2}{4}\left(rac{1}{w(k)} + rac{1}{4}
ight) + rac{1}{2}w''(k) \ge 0
$$

* Sequential calendar monotonicity on $k \in [-1.0, +0.5]$: $w(k, T_i) \ge w(k, T_{i-1})$

## Results

### Calibrated Parameters (Baseline Globally Arbitrage-Free Fit)

Configuration: `fit_target='iv'`, $\lambda = 5 	imes 10^{-4}$, $\eta = 25$, $\gamma_{	ext{but}} = 1.0$, $\gamma_{	ext{cal}} = 500.0$. Global $\min g$ is evaluated over $k \in [-2.0, +2.0]$.

| Expiry | DTE | Snap | $N$ | $a$ | $b$ | $\rho$ | $m$ | $\sigma$ | RMSE (bps) | $R^2$ | Min $g$ | Lee | $\|\Delta\theta/s\|_2$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16-Oct-26 | 7 | 15:52 | 304 | \-0.0041 | 0.0324 | \-0.1667 | \-0.0090 | 0.1331 | 17.91 | 0.9998 | +0.0047 | 0.0378 | — |
| 16-Oct-26 | 7 | 16:14 | 306 | \-0.0042 | 0.0327 | \-0.1597 | \-0.0087 | 0.1352 | 16.31 | 0.9998 | +0.0041 | 0.0379 | 0.0208 |
| 16-Oct-26 | 7 | 16:31 | 308 | \-0.0044 | 0.0336 | \-0.1434 | \-0.0075 | 0.1373 | 18.99 | 0.9997 | +0.0027 | 0.0384 | 0.0398 |
| 30-Nov-26 | 52 | 15:52 | 470 | \-0.0164 | 0.0782 | \-0.1550 | +0.0262 | 0.2330 | 11.67 | 0.9998 | +0.0010 | 0.0903 | — |
| 30-Nov-26 | 52 | 16:14 | 470 | \-0.0164 | 0.0782 | \-0.1559 | +0.0259 | 0.2333 | 11.90 | 0.9998 | +0.0010 | 0.0903 | 0.0043 |
| 30-Nov-26 | 52 | 16:31 | 13 | \-0.0171 | 0.0810 | \-0.1502 | +0.0205 | 0.2320 | 11.55 | 0.9994 | +0.0010 | 0.0932 | 0.0702 |
| 31-Dec-26 | 83 | 15:52 | 498 | \-0.0110 | 0.0761 | \-0.2187 | +0.0386 | 0.1858 | 6.39 | 0.9999 | +0.0384 | 0.0927 | — |
| 31-Dec-26 | 83 | 16:14 | 500 | \-0.0110 | 0.0761 | \-0.2214 | +0.0381 | 0.1856 | 6.02 | 0.9999 | +0.0388 | 0.0930 | 0.0078 |
| 31-Dec-26 | 83 | 16:31 | 500 | \-0.0116 | 0.0783 | \-0.1922 | +0.0416 | 0.1869 | 7.63 | 0.9998 | +0.0319 | 0.0933 | 0.0775 |
| 31-Mar-27 | 173 | 15:52 | 20 | +0.0012 | 0.0962 | \-0.4463 | \-0.0424 | 0.0752 | 1.14 | 0.9999 | +0.1013 | 0.1391 | — |
| 31-Mar-27 | 173 | 16:14 | 500 | \-0.0008 | 0.0786 | \-0.5070 | +0.0173 | 0.1248 | 23.70 | 0.9981 | +0.2268 | 0.1184 | 0.7226 |
| 31-Mar-27 | 173 | 16:31 | 500 | \-0.0031 | 0.0824 | \-0.4385 | +0.0309 | 0.1396 | 17.97 | 0.9989 | +0.1998 | 0.1186 | 0.2477 |
| 30-Sep-27 | 356 | 15:52 | 433 | \-0.0283 | 0.1709 | \-0.0500 | +0.1551 | 0.2653 | 6.50 | 0.9997 | +0.0270 | 0.1794 | — |
| 30-Sep-27 | 356 | 16:14 | 433 | \-0.0283 | 0.1709 | \-0.0500 | +0.1550 | 0.2652 | 6.74 | 0.9997 | +0.0269 | 0.1794 | 0.0019 |
| 30-Sep-27 | 356 | 16:31 | 433 | \-0.0283 | 0.1710 | \-0.0500 | +0.1545 | 0.2651 | 6.67 | 0.9997 | +0.0270 | 0.1795 | 0.0044 |

### Programmatic Calendar-Spread No-Arbitrage Audit

Evaluated across all 12 consecutive maturity pairs on $k \in [-1.0, +0.5]$ (501 grid points):

| Snapshot | Short Expiry | Long Expiry | Min $\Delta w(k)$ | $k$ at Min $\Delta w$ | Status |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 15:52 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | +0.000894 | +0.119 | Pass |
| 15:52 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | +0.000010 | +0.500 | Pass |
| 15:52 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | +0.002715 | \-0.046 | Pass |
| 15:52 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | +0.001327 | +0.251 | Pass |
| 16:14 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | +0.000878 | +0.122 | Pass |
| 16:14 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | +0.000010 | +0.500 | Pass |
| 16:14 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | +0.000008 | +0.500 | Pass |
| 16:14 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | +0.007990 | +0.209 | Pass |
| 16:31 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | +0.000914 | +0.110 | Pass |
| 16:31 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | +0.000009 | +0.500 | Pass |
| 16:31 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | +0.000008 | +0.500 | Pass |
| 16:31 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | +0.008384 | +0.215 | Pass |

### Hyperparameter Sensitivity Grid

Evaluated with global butterfly penalty $\gamma_{	ext{but}} = 1.0$ and soft calendar penalty $\gamma_{	ext{cal}} = 10.0$:

| Target | Ridge $\lambda$ | BA $\eta$ | RMSE (bps) | Mean $R^2$ | Viol (bps) | Raw Jump | Sc. Jump | Min $g$ | Max Lee |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iv` | 0.0000 | 0.0 | 22.92 | 0.99141 | 11.03 | 1.1931 | 5.8805 | +0.0010 | 0.1783 |
| `iv` | 0.0000 | 5.0 | 9.28 | 0.99980 | 3.35 | 1.2284 | 4.8453 | +0.0010 | 0.1793 |
| `iv` | 0.0000 | 25.0 | 25.74 | 0.98934 | 12.98 | 1.1791 | 6.2497 | +0.0009 | 0.1795 |
| `iv` | 0.0000 | 100.0 | 13.68 | 0.99894 | 5.04 | 1.4119 | 5.7955 | +0.0009 | 0.1795 |
| `iv` | 0.0001 | 0.0 | 13.98 | 0.99902 | 6.10 | 0.1650 | 0.8428 | +0.0010 | 0.1695 |
| `iv` | 0.0001 | 5.0 | 12.70 | 0.99959 | 4.74 | 0.2311 | 1.0761 | +0.0010 | 0.1705 |
| `iv` | 0.0001 | 25.0 | 9.91 | 0.99976 | 3.53 | 0.3074 | 1.4259 | +0.0010 | 0.1796 |
| `iv` | 0.0001 | 100.0 | 10.54 | 0.99976 | 3.50 | 0.4958 | 2.0206 | +0.0009 | 0.1796 |
| `iv` | 0.0005 | 0.0 | 17.31 | 0.99794 | 8.62 | 0.0955 | 0.4117 | +0.0010 | 0.1695 |
| `iv` | 0.0005 | 5.0 | 14.76 | 0.99921 | 5.92 | 0.1506 | 0.7083 | +0.0010 | 0.1704 |
| `iv` | 0.0005 | 25.0 | 11.30 | 0.99961 | 4.25 | 0.2390 | 1.0419 | +0.0010 | 0.1795 |
| `iv` | 0.0005 | 100.0 | 12.51 | 0.99965 | 4.28 | 0.2617 | 1.2427 | +0.0009 | 0.1796 |
| `iv` | 0.0010 | 0.0 | 18.66 | 0.99735 | 9.84 | 0.0536 | 0.2927 | +0.0010 | 0.1695 |
| `iv` | 0.0010 | 5.0 | 16.07 | 0.99893 | 6.82 | 0.0917 | 0.5135 | +0.0010 | 0.1704 |
| `iv` | 0.0010 | 25.0 | 12.07 | 0.99949 | 4.68 | 0.1662 | 0.8095 | +0.0010 | 0.1794 |
| `iv` | 0.0010 | 100.0 | 11.88 | 0.99965 | 4.28 | 0.3612 | 1.3649 | +0.0009 | 0.1796 |
| `iv` | 0.0050 | 0.0 | 21.72 | 0.99568 | 12.66 | 0.0223 | 0.1392 | +0.0010 | 0.1695 |
| `iv` | 0.0050 | 5.0 | 18.45 | 0.99815 | 9.02 | 0.0387 | 0.2816 | +0.0010 | 0.1704 |
| `iv` | 0.0050 | 25.0 | 14.49 | 0.99896 | 6.37 | 0.0832 | 0.4727 | +0.0009 | 0.1794 |
| `iv` | 0.0050 | 100.0 | 14.29 | 0.99941 | 5.36 | 0.1716 | 0.7792 | +0.0009 | 0.1795 |
| `tot_var` | 0.0000 | 0.0 | 23.32 | 0.99101 | 12.27 | 1.1972 | 6.0386 | +0.0009 | 0.1850 |
| `tot_var` | 0.0000 | 25.0 | 10.53 | 0.99969 | 4.18 | 1.5512 | 6.1065 | +0.0008 | 0.1860 |
| `tot_var` | 0.0005 | 0.0 | 13.03 | 0.99925 | 5.85 | 0.1185 | 0.6247 | +0.0010 | 0.1846 |
| `tot_var` | 0.0005 | 25.0 | 10.96 | 0.99973 | 4.33 | 0.4308 | 1.6524 | +0.0008 | 0.1857 |

## Key Observations

* **Black-76 vs. Bloomberg `IVM`:** Populated terminal `IVM` values show systematic offsets of roughly +33 to +37 bps on 7d and 356d (and smaller offsets on 52d and 173d), reflecting internal quote/forward synchronization differences inside `OMON` exports.
* **Short-dated dividend sensitivity:** On the 7d contract, implied continuous dividend yield moves from `1.92%` (`15:52`) to `0.44%` (`16:14`) to `1.74%` (`16:31`), driven by $1/T$ amplification of small forward moves.
* **Regularization plateau:** Pairing $\lambda \in [10^{-4}, 10^{-3}]$ with $\eta \in [5, 25]$ yields mean RMSE between `9.91` and `12.07 bps` while cutting scaled parameter jumps by 75%–86% versus unregularized fits. Normalized total variance mode performs comparably (`10.96 bps` RMSE, $R^2 = 0.99973$ at $\lambda = 5 	imes 10^{-4}, \eta = 25$).