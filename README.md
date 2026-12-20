# SVI Implied Volatility Surface Calibration on SPX / SPXW Options
This repository implements a static-arbitrage-free raw Stochastic Volatility Inspired (SVI) implied volatility surface calibration pipeline across 15 intraday Bloomberg `OMON` snapshots of `.SPX` / `.SPXW` index options recorded on **9 October 2026** (`15:52`, `16:14`, and `16:31` across five maturities: `16-Oct-26 (7d)`, `30-Nov-26 (52d)`, `31-Dec-26 (83d)`, `31-Mar-27 (173d)`, and `30-Sep-27 (356d)`).
## Key Results
- **Universe:** `6,339` raw option rows cleaned to `5,688` OTM quotes.
- **Baseline Regularized IV Fit** (`λ = 5×10⁻⁴`, `η = 25`, `γ_but = 1.0`, `γ_cal = 50.0`):
  - All 15 slices (unweighted): **11.69 bps** mean mid-IV RMSE, mean $R^2 = 0.9997$, mean bid-ask violation **3.77 bps**.
  - All 15 slices (quote-weighted): **11.17 bps**.
  - Full 13 chains (excluding truncated `N=20` and `N=13` exports): **12.52 bps** unweighted (**11.20 bps** quote-weighted).
- **Global Butterfly No-Arbitrage** ($k \in [-2, 2]$): $\min g(k) = +0.00097 > 0$, max Roger Lee wing slope $b(1+|\rho|) = 0.1795 \ll 2.0$, $\min w_{\min} = 0.000151 > 0$.
- **Calendar No-Arbitrage** ($k \in [-1.0, +1.0]$): **12/12** consecutive maturity pairs pass ($\min \Delta w = +7.794e-06$).
- **Regularization Interaction (`λ` and `η` must be paired):** Either penalty alone degrades fit quality relative to the unpenalized baseline (`27.73 bps`, `11/12` calendar pass)—using `λ = 5×10⁻⁴` alone (`η = 0`) worsens RMSE to **64.71 bps** (`41.64 bps` violation, `11/12` pass), and using `η = 5` alone (`λ = 0`) worsens RMSE to **50.19 bps** (`29.50 bps` violation, `10/12` pass). Pairing them at `λ = 5×10⁻⁴, η = 25` recovers **11.69 bps** RMSE and `12/12` calendar compliance. Although `λ = 1×10⁻⁴, η = 25` achieves slightly lower RMSE (`9.95 bps`), its **sum** of scaled L2 parameter jumps across the 10 snapshot transitions (`5 expiries × 2 adjacent pairs`: `15:52→16:14` and `16:14→16:31`) is `1.173`; the baseline `λ = 5×10⁻⁴, η = 25` trades `1.74 bps` of static error to cut that sum by **52.9%** (to `0.552`).
- **Total-Variance Mode** (Delta-method scaled by $4 w_{\text{atm}} T$): **9.81 bps** unweighted RMSE, mean $R^2 = 0.9998$, $\min g(k) = +0.00095$, **12/12** calendar pairs pass.
## Methodology & Modeling Assumptions
Raw SVI total implied variance is parameterized as:

$$w(k; \theta) = a + b \left[ \rho(k - m) + \sqrt{(k - m)^2 + \sigma^2} \right], \quad k = \ln(K/F)$$

- **Negative-Skew Prior (`ρ ≤ -0.05`):** Enforced as an *imposed equity-index modeling prior* rather than an empirical finding. On the longest maturity (`30-Sep-27`), $\rho$ binds at `-0.050000`; relaxing this cap yields $\rho \approx +0.0175$ to $+0.0179$ with only a `0.05 bps` RMSE change (`6.45–6.68 bps` vs. `6.50–6.74 bps`).
- **Dimensional Equivalence in Total-Variance Mode:** Near ATM, $\Delta w \approx 2\sigma T\,\Delta\sigma$, so normalizing squared variance residuals by $4 w_{\text{atm}} T$ places `total_variance` mode on the same first-order scale as `iv` mode, making $\lambda$ and $\eta$ directly comparable.
- **Penalty Scaling Balance:** The objective combines `fit_err`, bid-ask corridor penalty (`η`), grid-invariant butterfly density penalty (`γ_but = 1.0`, `mean + 10·max` violation below `1e-3`), grid-invariant calendar penalty (`γ_cal = 50.0` on $k \in [-1.0, +1.0]$), Roger Lee bound (`1e3`), analytical $w_{\min} \ge 10^{-6}$ floor (`1e6`), and scale-normalized ridge penalty (`λ = 5e-4`). At optimum, all 15 slices satisfy $w_{\min} \ge 1.51\times 10^{-4}$ (`neg_var_pen = 0`). The butterfly penalty (`but_pen`) actively engages during optimization (e.g., `7.1×10⁻¹⁰` to `6.7×10⁻⁹` on `30-Nov-26`), yielding a final global minimum of `min g = +0.00097` (≈ `+0.0010`), which sits at the `but_pen` threshold boundary (`1e-3`) rather than a rounding coincidence.
- **Optimization vs. Verification Grids:** Calendar monotonicity is penalized on a `201`-point grid over $k \in [-1.0, +1.0]$ and verified post-fit on a dense `1,001`-point grid over the same domain. Butterfly density $g(k)$ is penalized on a `401`-point grid over $k \in [-2.0, +2.0]$ and verified post-fit on a `2,001`-point grid over $[-2.0, +2.0]$ (replacing discrete grid sampling of `g(k)` with analytical extrema / root-finding is a natural future improvement).

### Per-Expiry RMSE (Mean Across 3 Snapshots): IV Mode (`11.69 bps`) vs. Total-Variance Mode (`9.81 bps`)

Virtually the entire `-16.1%` gap between total-variance mode (`9.81 bps`) and IV mode (`11.69 bps`) comes from the 7-day `16-Oct-26` slice, where dividing by `4 w_atm T` gives higher relative weight to the high-IV put wing (~48% IV vs. ~8.5% ATM):

| Expiry | DTE | IV Mode (bps) | Total-Var Mode (bps) | Diff (bps) | Diff (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `16-Oct-26` | 7 | 27.41 | 17.76 | -9.65 | -35.2% |
| `30-Nov-26` | 52 | 11.73 | 11.59 | -0.13 | -1.1% |
| `31-Dec-26` | 83 | 6.73 | 6.44 | -0.28 | -4.2% |
| `31-Mar-27` | 173 | 5.93 | 6.08 | +0.15 | +2.6% |
| `30-Sep-27` | 356 | 6.63 | 7.17 | +0.53 | +8.0% |

## Data Quality Notes
- **Settlement Mixing:** `16-Oct-26 (7d)` is AM-settled (`SPX`), whereas the other four expiries are PM-settled (`SPXW`).
- **Truncated Exports:** `31-Mar-27 @ 15:52` (`N=20`, $k \in [-0.412, -0.338]$) and `30-Nov-26 @ 16:31` (`N=13`, $k \in [-0.672, -0.309]$) lack near-ATM strikes; forward prices use a cross-chain median spot fallback. For those two truncated slices, the slice-median `w_mid` used as `atm_w` reflects wing variance rather than ATM variance (`0.04461` vs. `0.00995` on `31-Mar-27 15:52`, 4.5× higher; `0.02781` vs. `0.00221` on `30-Nov-26 16:31`, 12.6× higher). Because `tv_scale = 4·atm_w·T` inherits this wing-median value on truncated slices, their `total_variance` RMSE is not directly comparable to full-chain slices.
- **Timestamp Discrepancy (`16:10` vs. `16:14`):** All five files in the `16.14` snapshot carry the header string `Calls(16:10`. If exported at `16:10`, inter-snapshot intervals shift from `(22 min, 17 min)` to `(18 min, 21 min)`. Because the temporal ridge penalty penalizes unweighted step-to-step differences $\|\Delta\tilde{\theta}\|^2$ rather than rates per minute, its formula is invariant to this label, though slightly smaller market drift is expected over `18 min` than `22 min`.
- **7-Day Black-76 vs. Bloomberg IVM Discrepancy by $k$-Bucket:**

| Log-Moneyness Bucket | Count | Mean (bps) | Median (bps) | Min (bps) | Max (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `k < -0.10` | 275 | 59.99 | 57.56 | 26.98 | 105.74 |
| `-0.10 <= k < -0.03` | 307 | 33.33 | 33.07 | 13.77 | 70.97 |
| `-0.03 <= k <= 0.03` | 281 | 16.57 | 15.94 | -0.70 | 34.47 |
| `k > 0.03` | 55 | 17.31 | 16.82 | -5.62 | 33.35 |

Near-ATM differences average ~16.6 bps, while deep left-wing puts ($k < -0.10$) average ~60.0 bps (up to 105.7 bps) because the short horizon ($T = 7/365 \approx 0.019$) amplifies small forward/dividend differences between put-call parity $F$ and Bloomberg's internal forward.

## Complete Calendar No-Arbitrage Check (`k ∈ [-1.0, +1.0]`)

| Timestamp | Short Expiry | Long Expiry | Min Δw | k at Min Δw | Pass |
| :--- | :--- | :--- | ---: | ---: | :---: |
| 2026-10-09 15:52 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | 0.001166 | 0.090 | Pass |
| 2026-10-09 15:52 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | 0.000010 | 1.000 | Pass |
| 2026-10-09 15:52 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | 0.001189 | 0.100 | Pass |
| 2026-10-09 15:52 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | 0.008697 | 0.298 | Pass |
| 2026-10-09 16:14 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | 0.001153 | 0.090 | Pass |
| 2026-10-09 16:14 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | 0.000010 | 1.000 | Pass |
| 2026-10-09 16:14 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | 0.003136 | 0.222 | Pass |
| 2026-10-09 16:14 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | 0.008860 | 0.236 | Pass |
| 2026-10-09 16:31 | 16-Oct-26 (7d) | 30-Nov-26 (52d) | 0.001123 | 0.082 | Pass |
| 2026-10-09 16:31 | 30-Nov-26 (52d) | 31-Dec-26 (83d) | 0.000008 | 1.000 | Pass |
| 2026-10-09 16:31 | 31-Dec-26 (83d) | 31-Mar-27 (173d) | 0.002380 | 0.280 | Pass |
| 2026-10-09 16:31 | 31-Mar-27 (173d) | 30-Sep-27 (356d) | 0.009368 | 0.226 | Pass |

## Regularization Sensitivity Grid (`γ_cal = 50.0`, `γ_but = 1.0`, `k_cal ∈ [-1.0, +1.0]`)

| Target | λ | η | Mean RMSE (bps) | Wtd RMSE (bps) | Mean R² | Viol (bps) | Scaled Jump | Cal Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `iv` | 0.0000 | 0.0 | 27.73 | 30.43 | 0.9691 | 15.30 | 7.895 | 11/12 |
| `iv` | 0.0000 | 5.0 | 50.19 | 62.83 | 0.9414 | 29.50 | 6.893 | 10/12 |
| `iv` | 0.0000 | 25.0 | 20.26 | 23.95 | 0.9943 | 9.10 | 4.857 | 10/12 |
| `iv` | 0.0000 | 100.0 | 19.07 | 22.22 | 0.9960 | 7.53 | 5.434 | 10/12 |
| `iv` | 0.0001 | 0.0 | 44.63 | 51.10 | 0.9635 | 26.76 | 3.425 | 11/12 |
| `iv` | 0.0001 | 5.0 | 10.74 | 10.61 | 0.9998 | 3.71 | 0.799 | 12/12 |
| `iv` | 0.0001 | 25.0 | 9.95 | 9.85 | 0.9998 | 3.43 | 1.173 | 12/12 |
| `iv` | 0.0001 | 100.0 | 10.02 | 9.90 | 0.9998 | 3.42 | 1.330 | 12/12 |
| `iv` | 0.0005 | 0.0 | 64.71 | 75.62 | 0.9456 | 41.64 | 2.105 | 11/12 |
| `iv` | 0.0005 | 5.0 | 12.28 | 12.06 | 0.9996 | 4.46 | 0.570 | 12/12 |
| `iv` | 0.0005 | 25.0 | 11.69 | 11.17 | 0.9997 | 3.77 | 0.552 | 12/12 |
| `iv` | 0.0005 | 100.0 | 11.14 | 10.68 | 0.9997 | 3.63 | 0.938 | 12/12 |
| `iv` | 0.0010 | 0.0 | 74.52 | 87.68 | 0.9321 | 48.53 | 1.654 | 10/12 |
| `iv` | 0.0010 | 5.0 | 13.44 | 13.32 | 0.9995 | 5.22 | 0.436 | 12/12 |
| `iv` | 0.0010 | 25.0 | 11.52 | 11.08 | 0.9997 | 3.84 | 0.611 | 12/12 |
| `iv` | 0.0010 | 100.0 | 11.46 | 10.94 | 0.9997 | 3.76 | 0.853 | 12/12 |
| `total_variance` | 0.0000 | 0.0 | 46.42 | 52.48 | 0.9046 | 31.28 | 11.595 | 10/12 |
| `total_variance` | 0.0000 | 25.0 | 12.93 | 14.54 | 0.9990 | 5.33 | 2.576 | 11/12 |
| `total_variance` | 0.0005 | 0.0 | 94.52 | 111.00 | 0.8553 | 68.16 | 3.677 | 9/12 |
| `total_variance` | 0.0005 | 25.0 | 9.81 | 9.87 | 0.9998 | 3.84 | 0.612 | 12/12 |

## Charts
![1_svi_smiles_iv_and_total_variance.jpg](results/charts/1_svi_smiles_iv_and_total_variance.jpg)
![2_parameter_evolution_comparison.jpg](results/charts/2_parameter_evolution_comparison.jpg)
![3_residuals_and_bid_ask_violations.jpg](results/charts/3_residuals_and_bid_ask_violations.jpg)
![4_calibration_error_heatmap.png](results/charts/4_calibration_error_heatmap.png)
![5_3d_volatility_surfaces.jpg](results/charts/5_3d_volatility_surfaces.jpg)
![6_static_arbitrage_diagnostics.jpg](results/charts/6_static_arbitrage_diagnostics.jpg)
![7_all_15_smiles_model_comparison.jpg](results/charts/7_all_15_smiles_model_comparison.jpg)
