"""
SVI Volatility Surface Fitting Using Bloomberg SPX Options Data
Updated Complete Edition (Satisfying All Core & Extra Project Specifications)
Libraries Used:
  - pandas, numpy, matplotlib, seaborn, scipy, statsmodels, scikit-learn
Directory Structure Expected:
  project_root/
  ├── code/
  │   └── svi_bloomberg_project.py
  └── data/
      ├── 15.52/*.csv
      ├── 16.14/*.csv
      └── 16.31/*.csv
"""

import glob
import os
import re
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import brentq, minimize
import statsmodels.api as sm
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 150
sns.set_theme(style="whitegrid")


# =============================================================================
# 1. BLACK-SCHOLES / BLACK-76 IMPLIED VOLATILITY INVERSION
# =============================================================================
def black76_price(F: float, K: float, T: float, r: float, sigma: float, is_call: bool = True) -> float:
    """Computes European option price under Black-76 using forward price F."""
    disc = np.exp(-r * T)
    if sigma <= 1e-8 or T <= 0:
        return max(0.0, disc * (F - K) if is_call else disc * (K - F))
    sqrtT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * (sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if is_call:
        return disc * (F * stats.norm.cdf(d1) - K * stats.norm.cdf(d2))
    return disc * (K * stats.norm.cdf(-d2) - F * stats.norm.cdf(-d1))


def back_out_bs_iv(price: float, F: float, K: float, T: float, r: float, is_call: bool = True) -> float:
    """Inverts Black-Scholes/Black-76 formula via Brent root-finding to obtain implied volatility."""
    if pd.isna(price) or price <= 0 or F <= 0 or K <= 0 or T <= 0:
        return np.nan
    disc = np.exp(-r * T)
    intrinsic = max(0.0, disc * (F - K) if is_call else disc * (K - F))
    if price <= intrinsic + 1e-5:
        return np.nan
    try:
        return brentq(lambda s: black76_price(F, K, T, r, s, is_call) - price, 1e-4, 3.0, xtol=1e-6)
    except Exception:
        return np.nan


# =============================================================================
# 2. MULTI-FOLDER BLOOMBERG OMON PARSER (`15.52`, `16.14`, `16.31`)
# =============================================================================
def load_and_clean_bloomberg_folders(
    base_dir: str = ".",
    snapshot_folders: tuple = ("15.52", "16.14", "16.31"),
):
    """
    Loads all Bloomberg OMON .SPX CSV exports from the 3 snapshot subdirectories,
    infers Forward (F) and Spot (S0) via Put-Call Parity, backs out Black-Scholes IVs,
    computes both log-moneyness k = ln(K/F) and forward moneyness K/F, and cleans chains.
    """
    file_entries = []
    for folder in snapshot_folders:
        folder_path = os.path.join(base_dir, folder)
        if os.path.isdir(folder_path):
            for filepath in sorted(glob.glob(os.path.join(folder_path, "*.csv"))):
                file_entries.append((folder, filepath))

    if not file_entries:
        for filepath in sorted(glob.glob(os.path.join(base_dir, "SPX_OMON_*.csv"))):
            file_entries.append(("", filepath))

    if not file_entries:
        raise FileNotFoundError(
            f"No CSV files found inside subfolders {snapshot_folders} under '{base_dir}'."
        )

    all_quotes = []
    provenance_records = []

    for folder_tag, filepath in file_entries:
        fname = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8", errors="replace") as fp:
            l0 = fp.readline().strip()
            l1 = fp.readline().strip()
            l2 = fp.readline().strip()

        if folder_tag in ("15.52", "16.14", "16.31"):
            snapshot_ts = f"2026-10-09 {folder_tag.replace('.', ':')}"
        elif "15.52" in fname or "15:52" in l0:
            snapshot_ts = "2026-10-09 15:52"
        elif "16.14" in fname or "16:10" in l0:
            snapshot_ts = "2026-10-09 16:14"
        elif "16.31" in fname or "16:31" in l0:
            snapshot_ts = "2026-10-09 16:31"
        else:
            snapshot_ts = "2026-10-09 Unknown"

        m_meta = re.search(
            r"^([0-9A-Za-z-]+)\s+\((\d+)d\);\s*CSize\s*\d+;\s*;\s*IDiv\s*([0-9.]+);\s*R\s*([0-9.]+)",
            l2,
        )
        if not m_meta:
            continue
        expiry_str, dte_str, q_str, r_str = m_meta.groups()
        dte = int(dte_str)
        T = dte / 365.0
        q = float(q_str) / 100.0
        r = float(r_str) / 100.0
        disc = np.exp(-r * T)

        df = pd.read_csv(filepath, skiprows=3, header=None)
        df.columns = [
            "C_Strike", "C_Ticker", "C_Bid", "C_Ask", "C_IVM", "C_Volm", "C_Mid", "C_IVB", "C_IVA", "C_DM",
            "P_Strike", "P_Ticker", "P_Bid", "P_Ask", "P_IVM", "P_Volm", "P_Mid", "P_IVB", "P_IVA", "P_DM",
        ]

        # Recover Implied Forward F via Put-Call Parity near ATM
        valid_pcp = df[(df["C_Bid"] > 0.5) & (df["P_Bid"] > 0.5)].copy()
        valid_pcp["F_imp"] = valid_pcp["C_Strike"] + (valid_pcp["C_Mid"] - valid_pcp["P_Mid"]) / disc
        valid_pcp["atm_dist"] = (valid_pcp["C_Mid"] - valid_pcp["P_Mid"]).abs()
        nearest_atm = valid_pcp.nsmallest(min(25, len(valid_pcp)), "atm_dist")
        F = float(nearest_atm["F_imp"].median())
        S0 = float(F * np.exp(-(r - q) * T))

        kept_count = 0
        for _, row in df.iterrows():
            K = float(row["C_Strike"])
            is_call = K >= F
            prefix = "C_" if is_call else "P_"
            opt_type = "Call" if is_call else "Put"

            bid = float(row[prefix + "Bid"]) if pd.notna(row[prefix + "Bid"]) else np.nan
            ask = float(row[prefix + "Ask"]) if pd.notna(row[prefix + "Ask"]) else np.nan

            if pd.isna(bid) or pd.isna(ask) or bid <= 0.05 or ask <= bid:
                continue

            mid = 0.5 * (bid + ask)
            if (ask - bid) / mid > 0.60:
                continue

            iv_bid = back_out_bs_iv(bid, F, K, T, r, is_call)
            iv_mid = back_out_bs_iv(mid, F, K, T, r, is_call)
            iv_ask = back_out_bs_iv(ask, F, K, T, r, is_call)

            bbg_ivm = float(row[prefix + "IVM"]) / 100.0 if pd.notna(row[prefix + "IVM"]) else np.nan
            bbg_ivb = float(row[prefix + "IVB"]) / 100.0 if pd.notna(row[prefix + "IVB"]) else np.nan
            bbg_iva = float(row[prefix + "IVA"]) / 100.0 if pd.notna(row[prefix + "IVA"]) else np.nan

            iv_mid = iv_mid if pd.notna(iv_mid) else bbg_ivm
            iv_bid = iv_bid if pd.notna(iv_bid) else bbg_ivb
            iv_ask = iv_ask if pd.notna(iv_ask) else bbg_iva

            if pd.isna(iv_mid) or pd.isna(iv_bid) or pd.isna(iv_ask):
                continue
            if iv_ask <= iv_bid or iv_mid < 0.03 or iv_mid > 1.50:
                continue

            k_log = np.log(K / F)
            if k_log < -0.55 or k_log > 0.25:
                continue

            kept_count += 1
            all_quotes.append({
                "folder": folder_tag,
                "source_file": fname,
                "timestamp": snapshot_ts,
                "expiry": expiry_str,
                "dte": dte,
                "T": T,
                "r": r,
                "q": q,
                "spot": S0,
                "forward": F,
                "strike": K,
                "log_moneyness": k_log,
                "forward_moneyness": K / F,
                "option_type": opt_type,
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "bid_implied_volatility": iv_bid,
                "mid_implied_volatility": iv_mid,
                "ask_implied_volatility": iv_ask,
                "bbg_mid_iv": bbg_ivm,
                "w_bid": (iv_bid ** 2) * T,
                "w_mid": (iv_mid ** 2) * T,
                "w_ask": (iv_ask ** 2) * T,
            })

        provenance_records.append({
            "folder": folder_tag,
            "file_name": fname,
            "ticker_source": ".SPX (Bloomberg OMON)",
            "header_export_string": l0.split(",")[0].replace('"', ""),
            "snapshot_timestamp": snapshot_ts,
            "expiry": expiry_str,
            "dte": dte,
            "raw_strikes": len(df),
            "cleaned_otm_strikes": kept_count,
            "implied_spot": round(S0, 2),
            "implied_forward": round(F, 2),
            "risk_free_rate_pct": round(r * 100, 2),
            "dividend_yield_pct": round(q * 100, 2),
            "filters_applied": "OTM (Put K<F, Call K>=F), Bid>0.05, RelSpread<=60%, k in [-0.55, 0.25]",
        })

    return pd.DataFrame(all_quotes), pd.DataFrame(provenance_records)


# =============================================================================
# 3. SVI PARAMETERIZATION, STATIC ARBITRAGE CHECKS & CALIBRATION ENGINE
# =============================================================================
def svi_total_variance(k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Raw SVI total implied variance: w(k) = a + b * [ rho * (k - m) + sqrt((k - m)^2 + sigma^2) ]"""
    a, b, rho, m, sigma = theta
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def svi_butterfly_g(k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Gatheral & Jacquier (2014) butterfly no-arbitrage function g(k):
      g(k) = (1 - k * w'(k) / (2 * w(k)))^2 - (w'(k)^2 / 4) * (1 / w(k) + 0.25) + 0.5 * w''(k)
    Absence of static butterfly arbitrage requires g(k) >= 0 for all k.
    """
    a, b, rho, m, sigma = theta
    dk = k - m
    rad = np.sqrt(dk ** 2 + sigma ** 2)
    w = np.maximum(1e-10, a + b * (rho * dk + rad))
    w_p = b * (rho + dk / rad)
    w_pp = b * (sigma ** 2) / (rad ** 3)
    term1 = (1.0 - (k * w_p) / (2.0 * w)) ** 2
    term2 = 0.25 * (w_p ** 2) * (1.0 / w + 0.25)
    term3 = 0.5 * w_pp
    return term1 - term2 + term3


def fit_svi_surface(
    option_data: pd.DataFrame,
    snapshot_col: str = "timestamp",
    expiry_col: str = "expiry",
    strike_col: str = "strike",
    bid_iv_col: str = "bid_implied_volatility",
    mid_iv_col: str = "mid_implied_volatility",
    ask_iv_col: str = "ask_implied_volatility",
    spot_col: str = "spot",
    forward_col: str = "forward",
    lambda_ridge: float = 1.0,
    eta_bid_ask: float = 10.0,
    initial_params: list = None,
    fit_target: str = "iv",  # Supports both "iv" and "total_variance"
):
    """
    Calibrates SVI volatility smiles across expiries and sequential time snapshots.
    Supports both Implied Volatility ("iv") and Total Variance ("total_variance") modes,
    and computes static arbitrage diagnostics (Gatheral-Jacquier g(k) & Roger Lee wing bounds),
    scikit-learn R^2 goodness-of-fit, and statsmodels OLS residual bias p-values.
    """
    df = option_data.copy()
    df["k"] = np.log(df[strike_col] / df[forward_col])

    expiry_order = df.groupby(expiry_col)["dte"].first().sort_values().index.tolist()
    snapshots = sorted(df[snapshot_col].unique())

    bounds = [
        (-0.5, 1.5),     # a
        (1e-5, 2.0),     # b >= 0
        (-0.999, 0.999), # rho in (-1, 1)
        (-0.5, 0.5),     # m
        (1e-3, 1.0),     # sigma > 0
    ]

    param_records = []
    fitted_chunks = []

    for exp in expiry_order:
        exp_df = df[df[expiry_col] == exp]
        prev_theta = None

        for snap in snapshots:
            sub = exp_df[exp_df[snapshot_col] == snap].copy().sort_values("k")
            if len(sub) < 5:
                continue

            k = sub["k"].values
            T = float(sub["T"].iloc[0])
            iv_bid = sub[bid_iv_col].values
            iv_mid = sub[mid_iv_col].values
            iv_ask = sub[ask_iv_col].values

            w_bid = (iv_bid ** 2) * T
            w_mid = (iv_mid ** 2) * T
            w_ask = (iv_ask ** 2) * T

            atm_w = np.interp(0.0, k, w_mid) if (k.min() <= 0 <= k.max()) else np.median(w_mid)
            cold_x0 = np.array([max(1e-4, atm_w * 0.5), 0.10, -0.50, 0.0, 0.10])

            if initial_params is not None:
                x0 = np.array(initial_params, dtype=float)
            elif prev_theta is not None and lambda_ridge > 0:
                x0 = prev_theta.copy()
            else:
                x0 = cold_x0

            def objective(theta):
                w_hat = svi_total_variance(k, theta)
                neg_var_penalty = 1e4 * np.sum(np.minimum(0.0, w_hat) ** 2)
                w_hat_pos = np.maximum(1e-10, w_hat)
                iv_hat = np.sqrt(w_hat_pos / T)

                if fit_target == "total_variance":
                    scale = 1.0 / (T ** 2)
                    fit_to_mid_error = scale * np.mean((w_hat_pos - w_mid) ** 2)
                    below_bid = np.maximum(0.0, w_bid - w_hat_pos)
                    above_ask = np.maximum(0.0, w_hat_pos - w_ask)
                    bid_ask_penalty = eta_bid_ask * scale * np.mean(below_bid ** 2 + above_ask ** 2)
                else:
                    fit_to_mid_error = np.mean((iv_hat - iv_mid) ** 2)
                    below_bid = np.maximum(0.0, iv_bid - iv_hat)
                    above_ask = np.maximum(0.0, iv_hat - iv_ask)
                    bid_ask_penalty = eta_bid_ask * np.mean(below_bid ** 2 + above_ask ** 2)

                ridge_penalty = 0.0
                if prev_theta is not None and lambda_ridge > 0:
                    ridge_penalty = lambda_ridge * np.sum((theta - prev_theta) ** 2)

                return fit_to_mid_error + bid_ask_penalty + ridge_penalty + neg_var_penalty

            res = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            theta_hat = res.x
            prev_theta = theta_hat.copy()

            w_fit = np.maximum(1e-10, svi_total_variance(k, theta_hat))
            iv_fit = np.sqrt(w_fit / T)
            g_vals = svi_butterfly_g(k, theta_hat)

            sub["fitted_total_variance"] = w_fit
            sub["fitted_implied_volatility"] = iv_fit
            sub["iv_residual"] = iv_fit - iv_mid
            sub["w_residual"] = w_fit - w_mid
            sub["below_bid_iv"] = np.maximum(0.0, iv_bid - iv_fit)
            sub["above_ask_iv"] = np.maximum(0.0, iv_fit - iv_ask)
            sub["bid_ask_violation_bps"] = (sub["below_bid_iv"] + sub["above_ask_iv"]) * 10000.0
            sub["outside_bid_ask"] = sub["bid_ask_violation_bps"] > 0.5
            sub["butterfly_g"] = g_vals
            fitted_chunks.append(sub)

            rmse_bps = np.sqrt(np.mean((iv_fit - iv_mid) ** 2)) * 10000.0
            mae_bps = np.mean(np.abs(iv_fit - iv_mid)) * 10000.0
            r2_iv = float(r2_score(iv_mid, iv_fit)) if len(sub) > 2 else np.nan
            mean_viol_bps = float(np.mean(sub["bid_ask_violation_bps"]))
            viol_pct = float(np.mean(sub["outside_bid_ask"]) * 100.0)
            min_g = float(np.min(g_vals))
            roger_lee_bound = float(theta_hat[1] * (1.0 + abs(theta_hat[2])))

            X_ols = sm.add_constant(k)
            ols_fit = sm.OLS((iv_fit - iv_mid) * 10000.0, X_ols).fit()
            ols_slope_pval = float(ols_fit.pvalues[1]) if len(ols_fit.pvalues) > 1 else np.nan

            param_records.append({
                "expiry": exp,
                "dte": int(sub["dte"].iloc[0]),
                "timestamp": snap,
                "n_strikes": len(sub),
                "a": theta_hat[0],
                "b": theta_hat[1],
                "rho": theta_hat[2],
                "m": theta_hat[3],
                "sigma": theta_hat[4],
                "rmse_iv_bps": rmse_bps,
                "mae_iv_bps": mae_bps,
                "r2_score": r2_iv,
                "mean_violation_bps": mean_viol_bps,
                "violation_rate_pct": viol_pct,
                "min_butterfly_g": min_g,
                "roger_lee_wing_bound": roger_lee_bound,
                "residual_slope_pval": ols_slope_pval,
            })

    params_df = pd.DataFrame(param_records)
    params_df["param_jump_l2"] = np.nan
    for exp, grp in params_df.groupby("expiry"):
        vecs = grp[["a", "b", "rho", "m", "sigma"]].values
        jumps = [np.nan] + [float(np.linalg.norm(vecs[i] - vecs[i - 1])) for i in range(1, len(vecs))]
        params_df.loc[grp.index, "param_jump_l2"] = jumps

    fitted_data = pd.concat(fitted_chunks, ignore_index=True)
    summary_stats = {
        "fit_target": fit_target,
        "lambda_ridge": lambda_ridge,
        "eta_bid_ask": eta_bid_ask,
        "mean_rmse_bps": float(params_df["rmse_iv_bps"].mean()),
        "mean_mae_bps": float(params_df["mae_iv_bps"].mean()),
        "mean_r2": float(params_df["r2_score"].mean()),
        "mean_violation_bps": float(params_df["mean_violation_bps"].mean()),
        "total_param_jump_l2": float(params_df["param_jump_l2"].sum()),
        "min_butterfly_g": float(params_df["min_butterfly_g"].min()),
        "max_roger_lee_bound": float(params_df["roger_lee_wing_bound"].max()),
    }

    return {
        "params_df": params_df,
        "fitted_data": fitted_data,
        "summary_stats": summary_stats,
    }


# =============================================================================
# 4. VISUALIZATION & DIAGNOSTICS SUITE (7 CHARTS)
# =============================================================================
def generate_all_project_charts(res_unpen, res_ba, res_full, out_dir="output_charts"):
    os.makedirs(out_dir, exist_ok=True)
    fitted_full = res_full["fitted_data"]
    params_unpen = res_unpen["params_df"]
    params_full = res_full["params_df"]

    snap_target = "2026-10-09 16:14"
    snapshots = ["2026-10-09 15:52", "2026-10-09 16:14", "2026-10-09 16:31"]
    expiries = ["16-Oct-26", "30-Nov-26", "31-Dec-26", "31-Mar-27", "30-Sep-27"]

    # Chart 1: Implied Volatility & Total Variance Smiles (Snapshot 16:14)
    fig, axes = plt.subplots(2, 5, figsize=(22, 8.5), sharex=False)
    for idx, exp in enumerate(expiries):
        sub = fitted_full[(fitted_full["expiry"] == exp) & (fitted_full["timestamp"] == snap_target)].sort_values("k")
        ax_iv = axes[0, idx]
        ax_iv.fill_between(
            sub["k"], sub["bid_implied_volatility"] * 100, sub["ask_implied_volatility"] * 100,
            color="lightgray", alpha=0.6, label="Bid-Ask IV Band"
        )
        ax_iv.scatter(sub["k"], sub["mid_implied_volatility"] * 100, s=10, color="navy", alpha=0.6, label="Mid IV")
        ax_iv.plot(sub["k"], sub["fitted_implied_volatility"] * 100, color="crimson", lw=2.0, label="Fitted SVI")
        ax_iv.set_title(f"{exp} ({int(sub['dte'].iloc[0])}d) - IV Smile")
        ax_iv.set_ylabel("Implied Volatility (%)" if idx == 0 else "")
        if idx == 0:
            ax_iv.legend(fontsize=8)

        ax_w = axes[1, idx]
        ax_w.scatter(sub["k"], sub["w_mid"], s=10, color="darkgreen", alpha=0.6, label="Market w(k)")
        ax_w.plot(sub["k"], sub["fitted_total_variance"], color="darkorange", lw=2.0, label="SVI w(k)")
        ax_w.set_title(f"{exp} - Total Variance w(k)")
        ax_w.set_xlabel("Log-Moneyness k = ln(K/F)")
        ax_w.set_ylabel("Total Variance w(k)" if idx == 0 else "")
        if idx == 0:
            ax_w.legend(fontsize=8)

    plt.suptitle(f"SPX Market Smiles vs. Fitted SVI Curves (Snapshot: {snap_target})", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_svi_smiles_iv_and_total_variance.png"), bbox_inches="tight")
    plt.close()

    # Chart 2: Parameter Time-Series Evolution
    param_names = ["a", "b", "rho", "m", "sigma"]
    fig, axes = plt.subplots(2, 5, figsize=(22, 8), sharex=True)
    for j, p in enumerate(param_names):
        for exp in expiries:
            u_sub = params_unpen[params_unpen["expiry"] == exp].sort_values("timestamp")
            r_sub = params_full[params_full["expiry"] == exp].sort_values("timestamp")
            short_ts = [t.split(" ")[1] for t in u_sub["timestamp"]]
            axes[0, j].plot(short_ts, u_sub[p], marker="o", lw=1.8, label=exp)
            axes[1, j].plot(short_ts, r_sub[p], marker="s", lw=1.8, label=exp)
        axes[0, j].set_title(f"Unpenalized: {p}")
        axes[1, j].set_title(f"Ridge-Penalized: {p}")
        axes[1, j].set_xlabel("Snapshot Time")

    axes[0, 0].set_ylabel("Parameter Value (λ=0)")
    axes[1, 0].set_ylabel("Parameter Value (λ=5e-4)")
    axes[0, -1].legend(title="Expiry", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.suptitle("SVI Parameter Stability Across Snapshots: Unpenalized vs. Ridge-Regularized", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_parameter_evolution_comparison.png"), bbox_inches="tight")
    plt.close()

    # Chart 3: Residuals & Bid-Ask Violation Corridor
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), sharey=False)
    for idx, exp in enumerate(expiries):
        sub = fitted_full[(fitted_full["expiry"] == exp) & (fitted_full["timestamp"] == snap_target)].sort_values("k")
        half_spread_bps = 0.5 * (sub["ask_implied_volatility"] - sub["bid_implied_volatility"]) * 10000.0
        res_bps = sub["iv_residual"] * 10000.0
        axes[idx].fill_between(
            sub["k"], -half_spread_bps, half_spread_bps, color="lightgreen", alpha=0.4, label="±Half Bid-Ask Spread"
        )
        axes[idx].scatter(
            sub["k"], res_bps, c=sub["outside_bid_ask"].map({True: "red", False: "navy"}), s=12, alpha=0.7
        )
        axes[idx].axhline(0, color="black", lw=1, ls="--")
        axes[idx].set_title(f"{exp} Residuals (Red = Outside Bid-Ask)")
        axes[idx].set_xlabel("Log-Moneyness k")
        if idx == 0:
            axes[idx].set_ylabel("IV Residual (Fitted - Mid, bps)")
            axes[idx].legend(fontsize=8)

    plt.suptitle(f"SVI Calibration Residuals vs. Bid-Ask Spread Corridor ({snap_target})", fontsize=13, y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_residuals_and_bid_ask_violations.png"), bbox_inches="tight")
    plt.close()

    # Chart 4: Heatmap of Fitting Errors
    piv_rmse = params_full.pivot(index="expiry", columns="timestamp", values="rmse_iv_bps").loc[expiries]
    plt.figure(figsize=(8, 5))
    sns.heatmap(piv_rmse, annot=True, fmt=".2f", cmap="YlOrRd", cbar_kws={"label": "RMSE (bps of IV)"})
    plt.title("Calibration Error Heatmap (RMSE in bps) Across Expiry & Snapshot")
    plt.ylabel("Option Expiry")
    plt.xlabel("Snapshot Timestamp")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_calibration_error_heatmap.png"), bbox_inches="tight")
    plt.close()

    # Chart 5: 3D Implied Volatility Surfaces
    sub_3d = fitted_full[fitted_full["timestamp"] == snap_target].copy()
    k_grid = np.linspace(-0.45, 0.20, 60)
    p_snap = params_full[params_full["timestamp"] == snap_target].sort_values("dte")
    K_mesh, T_mesh = np.meshgrid(k_grid, p_snap["dte"].values)
    IV_surface = np.zeros_like(K_mesh, dtype=float)

    for i, (_, row_p) in enumerate(p_snap.iterrows()):
        theta_i = [row_p["a"], row_p["b"], row_p["rho"], row_p["m"], row_p["sigma"]]
        w_grid = np.maximum(1e-8, svi_total_variance(k_grid, theta_i))
        IV_surface[i, :] = np.sqrt(w_grid / (row_p["dte"] / 365.0)) * 100.0

    fig = plt.figure(figsize=(16, 6.5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(
        sub_3d["k"], sub_3d["dte"], sub_3d["mid_implied_volatility"] * 100.0,
        c=sub_3d["mid_implied_volatility"] * 100.0, cmap="viridis", s=8, alpha=0.8
    )
    ax1.set_title(f"3D Market Mid Implied Volatility Surface ({snap_target})")
    ax1.set_xlabel("Log-Moneyness k")
    ax1.set_ylabel("Days to Expiry (DTE)")
    ax1.set_zlabel("Implied Volatility (%)")
    ax1.view_init(elev=25, azim=-135)

    ax2 = fig.add_subplot(122, projection="3d")
    surf = ax2.plot_surface(K_mesh, T_mesh, IV_surface, cmap="plasma", alpha=0.88, edgecolor="none")
    ax2.scatter(
        sub_3d["k"], sub_3d["dte"], sub_3d["mid_implied_volatility"] * 100.0,
        color="black", s=4, alpha=0.35
    )
    ax2.set_title(f"3D SVI-Fitted Implied Volatility Surface ({snap_target})")
    ax2.set_xlabel("Log-Moneyness k")
    ax2.set_ylabel("Days to Expiry (DTE)")
    ax2.set_zlabel("Implied Volatility (%)")
    ax2.view_init(elev=25, azim=-135)
    fig.colorbar(surf, ax=ax2, shrink=0.5, pad=0.1, label="Fitted IV (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "5_3d_volatility_surfaces.png"), bbox_inches="tight")
    plt.close()

    # Chart 6: Static No-Arbitrage Verification (Calendar Total Variance & Butterfly g(k) >= 0)
    fig, (ax_cal, ax_but) = plt.subplots(1, 2, figsize=(16, 5.5))
    k_dense = np.linspace(-0.45, 0.20, 200)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for idx, (_, row_p) in enumerate(p_snap.iterrows()):
        theta = [row_p["a"], row_p["b"], row_p["rho"], row_p["m"], row_p["sigma"]]
        w_curve = svi_total_variance(k_dense, theta)
        g_curve = svi_butterfly_g(k_dense, theta)
        label_str = f"{row_p['expiry']} ({int(row_p['dte'])}d)"
        ax_cal.plot(k_dense, w_curve, lw=2.2, color=colors[idx], label=label_str)
        ax_but.plot(k_dense, g_curve, lw=2.2, color=colors[idx], label=f"{label_str} (min g={row_p['min_butterfly_g']:.3f})")

    ax_cal.set_title("Calendar No-Arbitrage Check: Total Variance w(k, T) Monotonicity")
    ax_cal.set_xlabel("Log-Moneyness k = ln(K/F)")
    ax_cal.set_ylabel("Total Implied Variance w(k, T)")
    ax_cal.legend(title="Expiry (DTE)")

    ax_but.axhline(0.0, color="crimson", ls="--", lw=1.5, label="No-Arbitrage Boundary g(k) = 0")
    ax_but.set_title("Butterfly No-Arbitrage Check: Gatheral-Jacquier Density Condition g(k) ≥ 0")
    ax_but.set_xlabel("Log-Moneyness k = ln(K/F)")
    ax_but.set_ylabel("Butterfly Function g(k)")
    ax_but.legend(title="Expiry (Min g(k))", fontsize=8.5)

    plt.suptitle(f"Static No-Arbitrage Verification Across Calibrated SVI Surface ({snap_target})", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "6_static_arbitrage_diagnostics.png"), bbox_inches="tight")
    plt.close()

    # Chart 7: All 15 Smiles Grid Comparing Unpenalized, Bid-Ask Penalized, and Full Regularized
    fig, axes = plt.subplots(3, 5, figsize=(22, 11.5), sharex=False)
    for row_idx, snap in enumerate(snapshots):
        for col_idx, exp in enumerate(expiries):
            ax = axes[row_idx, col_idx]
            sub_u = res_unpen["fitted_data"][(res_unpen["fitted_data"]["expiry"] == exp) & (res_unpen["fitted_data"]["timestamp"] == snap)].sort_values("k")
            sub_b = res_ba["fitted_data"][(res_ba["fitted_data"]["expiry"] == exp) & (res_ba["fitted_data"]["timestamp"] == snap)].sort_values("k")
            sub_f = res_full["fitted_data"][(res_full["fitted_data"]["expiry"] == exp) & (res_full["fitted_data"]["timestamp"] == snap)].sort_values("k")

            ax.fill_between(sub_f["k"], sub_f["bid_implied_volatility"] * 100, sub_f["ask_implied_volatility"] * 100, color="lightgray", alpha=0.65, label="Bid-Ask Band")
            ax.scatter(sub_f["k"], sub_f["mid_implied_volatility"] * 100, s=8, color="black", alpha=0.45, label="Market Mid IV")
            ax.plot(sub_u["k"], sub_u["fitted_implied_volatility"] * 100, color="royalblue", ls="--", lw=1.4, label="Unpenalized (λ=0, η=0)")
            ax.plot(sub_b["k"], sub_b["fitted_implied_volatility"] * 100, color="darkorange", ls=":", lw=1.6, label="Bid-Ask Only (λ=0, η=25)")
            ax.plot(sub_f["k"], sub_f["fitted_implied_volatility"] * 100, color="crimson", lw=1.8, label="Full Reg (λ=5e-4, η=25)")

            short_snap = snap.split(" ")[1]
            ax.set_title(f"{exp} @ {short_snap} (N={len(sub_f)})", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"Snap {short_snap}\nImplied Vol (%)")
            if row_idx == 2:
                ax.set_xlabel("Log-Moneyness k")
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=7, loc="upper right")

    plt.suptitle("Complete 15-Slice SVI Smile Comparison: Unpenalized vs. Bid-Ask Penalized vs. Full Ridge+Bid-Ask", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "7_all_15_smiles_model_comparison.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 5. HYPERPARAMETER SENSITIVITY GRID (TESTING LAMBDA, ETA & TARGET SPACE)
# =============================================================================
def evaluate_hyperparameter_sensitivity(quotes_df):
    records = []
    for fit_mode in ["iv", "total_variance"]:
        for lam in [0.0, 1e-4, 5e-4, 1e-3, 5e-3]:
            for eta in [0.0, 5.0, 25.0, 100.0]:
                if fit_mode == "total_variance" and (lam not in [0.0, 5e-4] or eta not in [0.0, 25.0]):
                    continue
                res = fit_svi_surface(quotes_df, lambda_ridge=lam, eta_bid_ask=eta, fit_target=fit_mode)
                s = res["summary_stats"]
                records.append({
                    "fit_target": fit_mode,
                    "lambda_ridge": lam,
                    "eta_bid_ask": eta,
                    "mean_rmse_bps": round(s["mean_rmse_bps"], 2),
                    "mean_r2": round(s["mean_r2"], 5),
                    "mean_violation_bps": round(s["mean_violation_bps"], 2),
                    "total_param_jump_l2": round(s["total_param_jump_l2"], 4),
                    "min_butterfly_g": round(s["min_butterfly_g"], 4),
                    "max_roger_lee_bound": round(s["max_roger_lee_bound"], 4),
                })
    return pd.DataFrame(records)


# =============================================================================
# MAIN EXECUTION (CONFIGURED FOR project_root/code/ AND project_root/data/)
# =============================================================================
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    if not os.path.isdir(DATA_DIR):
        DATA_DIR = "."  # Fallback if run directly in flat workspace
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output") if os.path.isdir(os.path.join(PROJECT_ROOT, "data")) else "output"
    CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print(f"1. Loading Bloomberg OMON CSV files from: {DATA_DIR}")
    quotes_df, provenance_df = load_and_clean_bloomberg_folders(
        base_dir=DATA_DIR,
        snapshot_folders=("15.52", "16.14", "16.31"),
    )
    provenance_df.to_csv(os.path.join(OUTPUT_DIR, "data_provenance_table.csv"), index=False)
    quotes_df.to_csv(os.path.join(OUTPUT_DIR, "cleaned_spx_option_chain_quotes.csv"), index=False)
    print(f"   Saved {len(quotes_df)} cleaned OTM quotes across {len(provenance_df)} files.")

    print("2. Fitting Unpenalized, Bid-Ask Penalized, Full IV-Space, and Total-Variance-Space SVI models...")
    res_unpen = fit_svi_surface(quotes_df, lambda_ridge=0.0, eta_bid_ask=0.0, fit_target="iv")
    res_ba = fit_svi_surface(quotes_df, lambda_ridge=0.0, eta_bid_ask=25.0, fit_target="iv")
    res_full = fit_svi_surface(quotes_df, lambda_ridge=5e-4, eta_bid_ask=25.0, fit_target="iv")
    res_w = fit_svi_surface(quotes_df, lambda_ridge=5e-4, eta_bid_ask=25.0, fit_target="total_variance")

    res_unpen["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_unpenalized.csv"), index=False)
    res_ba["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_bid_ask_only.csv"), index=False)
    res_full["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_full_regularized.csv"), index=False)
    res_w["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_total_variance_mode.csv"), index=False)
    res_full["fitted_data"].to_csv(os.path.join(OUTPUT_DIR, "svi_fitted_quotes_and_diagnostics.csv"), index=False)

    print("3. Running Sensitivity Analysis on (lambda_ridge, eta_bid_ask, fit_target)...")
    sens_df = evaluate_hyperparameter_sensitivity(quotes_df)
    sens_df.to_csv(os.path.join(OUTPUT_DIR, "hyperparameter_sensitivity_grid.csv"), index=False)
    print(sens_df.to_string(index=False))

    print(f"4. Generating all 7 project figures in: {CHARTS_DIR}")
    generate_all_project_charts(res_unpen, res_ba, res_full, out_dir=CHARTS_DIR)
    print(f"Complete! All CSV tables and PNG plots are saved in: {OUTPUT_DIR}")

