"""
SVI Volatility Surface Fitting Using Bloomberg .SPX Options Data (FIXED EDITION)
Fixes applied relative to original svi_bloomberg_project.py:
  1. Drops hard dependency on statsmodels (uses scipy.stats.linregress directly)
  2. Adds explicit C_Strike == P_Strike assertion, AM/PM settlement tagging (SPX vs SPXW),
     header timestamp mismatch logging (16:10 vs 16.14), and Black-76 vs BBG IVM diagnostics
  3. Flags truncated chains where Put-Call Parity lacks near-ATM strikes (k not near 0)
     and computes cross-chain median spot S0 fallback for accurate forward recovery
  4. Fixes total_variance mode collapse by removing the flat np.maximum(1e-10, w_hat) kink,
     matching penalty scaling (mean & 1/T^2), and enforcing analytical w_min > 0
  5. Adds global Gatheral-Jacquier butterfly constraint g(k) >= 0 on k in [-2.0, +2.0]
     plus Roger Lee bound b(1 + |rho|) <= 2.0 during optimization (multi-start L-BFGS-B)
     to eliminate negative butterfly density outside observed strikes and pathological
     positive-rho equity skew flips (30-Nov-26 and 30-Sep-27)
  6. Adds scale-normalized temporal ridge regularization & reports both raw and scaled ||dTheta||_2
  7. Implements programmatic calendar-spread monotonicity verification dw/dT >= 0
     across all consecutive maturities and snapshots on k in [-1.0, +0.5]
  8. Aligns default hyperparameters (lambda_ridge=5e-4, eta_bid_ask=25.0) and supports
     both nested (15.52/*.csv) and flat directory layouts
"""

import glob
import os
import re
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import brentq, minimize
try:
    from sklearn.metrics import r2_score
except ImportError:
    def r2_score(y_true, y_pred):
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 150
sns.set_theme(style="whitegrid")


# Default parameter characteristic scales for dimensionless ridge regularization
DEFAULT_PARAM_SCALES = np.array([0.02, 0.10, 0.50, 0.10, 0.15])


# =============================================================================
# 1. BLACK-76 PRICING & IMPLIED VOLATILITY INVERSION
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
    """Inverts Black-76 formula via Brent root-finding to obtain implied volatility."""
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
# 2. MULTI-FOLDER / FLAT BLOOMBERG OMON PARSER WITH INTEGRITY CHECKS
# =============================================================================
def load_and_clean_bloomberg_folders(
    base_dir: str = ".",
    snapshot_folders: tuple = ("15.52", "16.14", "16.31"),
    use_cross_chain_spot_for_truncated: bool = True,
):
    """
    Loads all Bloomberg OMON .SPX/.SPXW CSV exports, validates strike alignment,
    tags AM vs PM settlement type, infers Forward (F) and Spot (S0) via Put-Call Parity
    (with cross-chain median spot fallback for truncated chains lacking near-ATM strikes),
    inverts Black-76 IVs, and records Black-76 vs Bloomberg IVM discrepancy metrics.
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
            f"No CSV files found inside subfolders {snapshot_folders} or directly in '{base_dir}'."
        )

    # First pass: parse headers, raw chains, and preliminary Put-Call Parity F/S0
    parsed_files = []
    for folder_tag, filepath in file_entries:
        fname = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8", errors="replace") as fp:
            l0 = fp.readline().strip()
            _l1 = fp.readline().strip()
            l2 = fp.readline().strip()

        hdr_export = l0.split(",")[0].replace('"', "")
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

        ts_mismatch_note = ""
        if "16:14" in snapshot_ts and "16:10" in hdr_export:
            ts_mismatch_note = "Header says 16:10 while filename/folder says 16.14"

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

        # Integrity assertion: Call and Put strikes must align row-by-row
        if not (df["C_Strike"] == df["P_Strike"]).all():
            raise ValueError(f"Strike mismatch between calls and puts in {fname}")

        # Tag settlement type: SPX = AM-settled monthly, SPXW = PM-settled weekly/EOM
        ticker_root = str(df["C_Ticker"].iloc[0]).split()[0]
        settlement_type = "AM" if ticker_root == "SPX" else "PM"

        # Preliminary Put-Call Parity
        valid_pcp = df[(df["C_Bid"] > 0.5) & (df["P_Bid"] > 0.5)].copy()
        valid_pcp["F_imp"] = valid_pcp["C_Strike"] + (valid_pcp["C_Mid"] - valid_pcp["P_Mid"]) / disc
        valid_pcp["atm_dist"] = (valid_pcp["C_Mid"] - valid_pcp["P_Mid"]).abs()
        nearest_atm = valid_pcp.nsmallest(min(25, len(valid_pcp)), "atm_dist")

        F_raw = float(nearest_atm["F_imp"].median())
        S0_raw = float(F_raw * np.exp(-(r - q) * T))
        pcp_k_min = float(np.log(nearest_atm["C_Strike"].min() / F_raw))
        pcp_k_max = float(np.log(nearest_atm["C_Strike"].max() / F_raw))
        # Check whether the PCP pairs actually straddle or sit near ATM
        pcp_is_near_atm = bool((pcp_k_min <= 0.05) and (pcp_k_max >= -0.05) and len(df) >= 50)

        parsed_files.append({
            "folder_tag": folder_tag,
            "fname": fname,
            "hdr_export": hdr_export,
            "ts_mismatch_note": ts_mismatch_note,
            "snapshot_ts": snapshot_ts,
            "expiry_str": expiry_str,
            "dte": dte,
            "T": T,
            "r": r,
            "q": q,
            "disc": disc,
            "ticker_root": ticker_root,
            "settlement_type": settlement_type,
            "df": df,
            "F_raw": F_raw,
            "S0_raw": S0_raw,
            "pcp_is_near_atm": pcp_is_near_atm,
            "pcp_k_range": f"[{pcp_k_min:+.3f}, {pcp_k_max:+.3f}]",
            "pcp_f_std": float(nearest_atm["F_imp"].std()),
        })

    # Compute cross-chain median spot S0 per snapshot using only near-ATM full chains
    snap_median_spot = {}
    for pf in parsed_files:
        ts = pf["snapshot_ts"]
        if ts not in snap_median_spot:
            full_s0 = [x["S0_raw"] for x in parsed_files if x["snapshot_ts"] == ts and x["pcp_is_near_atm"]]
            snap_median_spot[ts] = float(np.median(full_s0)) if full_s0 else np.nan

    # Second pass: filter OTM quotes and invert Black-76 IVs
    all_quotes = []
    provenance_records = []

    for pf in parsed_files:
        ts = pf["snapshot_ts"]
        F = pf["F_raw"]
        S0 = pf["S0_raw"]
        f_source = "PCP (near-ATM)"

        if not pf["pcp_is_near_atm"]:
            if use_cross_chain_spot_for_truncated and pd.notna(snap_median_spot[ts]):
                S0 = snap_median_spot[ts]
                F = float(S0 * np.exp((pf["r"] - pf["q"]) * pf["T"]))
                f_source = "Cross-chain median S0 (truncated chain)"
            else:
                f_source = "PCP (deep ITM/OTM - truncated chain!)"

        df = pf["df"]
        T, r = pf["T"], pf["r"]
        kept_count = 0
        ivm_diffs_bps = []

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

            iv_mid_src = "Black76" if pd.notna(iv_mid) else "BBG_Fallback"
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

            diff_bps = (iv_mid - bbg_ivm) * 10000.0 if pd.notna(bbg_ivm) else np.nan
            if pd.notna(diff_bps):
                ivm_diffs_bps.append(diff_bps)

            kept_count += 1
            all_quotes.append({
                "folder": pf["folder_tag"],
                "source_file": pf["fname"],
                "timestamp": ts,
                "expiry": pf["expiry_str"],
                "settlement_type": pf["settlement_type"],
                "dte": pf["dte"],
                "T": T,
                "r": r,
                "q": pf["q"],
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
                "iv_mid_source": iv_mid_src,
                "b76_minus_bbg_bps": diff_bps,
                "w_bid": (iv_bid ** 2) * T,
                "w_mid": (iv_mid ** 2) * T,
                "w_ask": (iv_ask ** 2) * T,
            })

        provenance_records.append({
            "folder": pf["folder_tag"],
            "file_name": pf["fname"],
            "ticker_root": pf["ticker_root"],
            "settlement_type": pf["settlement_type"],
            "header_export_string": pf["hdr_export"],
            "ts_mismatch_note": pf["ts_mismatch_note"],
            "snapshot_timestamp": ts,
            "expiry": pf["expiry_str"],
            "dte": pf["dte"],
            "raw_strikes": len(df),
            "cleaned_otm_strikes": kept_count,
            "pcp_is_near_atm": pf["pcp_is_near_atm"],
            "pcp_k_range": pf["pcp_k_range"],
            "forward_source": f_source,
            "implied_spot": round(S0, 2),
            "implied_forward": round(F, 2),
            "raw_pcp_forward": round(pf["F_raw"], 2),
            "risk_free_rate_pct": round(r * 100, 2),
            "dividend_yield_pct": round(pf["q"] * 100, 2),
            "mean_b76_minus_bbg_bps": round(float(np.mean(ivm_diffs_bps)), 2) if ivm_diffs_bps else np.nan,
            "max_abs_b76_minus_bbg_bps": round(float(np.max(np.abs(ivm_diffs_bps))), 2) if ivm_diffs_bps else np.nan,
        })

    return pd.DataFrame(all_quotes), pd.DataFrame(provenance_records)


# =============================================================================
# 3. SVI PARAMETERIZATION, GLOBAL NO-ARBITRAGE CHECKS & FIXED CALIBRATION
# =============================================================================
def svi_total_variance(k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Raw SVI total implied variance: w(k) = a + b * [ rho * (k - m) + sqrt((k - m)^2 + sigma^2) ]"""
    a, b, rho, m, sigma = theta
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def svi_min_total_variance(theta: np.ndarray) -> float:
    """Exact global minimum of raw SVI total implied variance: a + b * sigma * sqrt(1 - rho^2)."""
    a, b, rho, _m, sigma = theta
    return float(a + b * sigma * np.sqrt(max(0.0, 1.0 - rho ** 2)))


def svi_butterfly_g(k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Gatheral & Jacquier (2014) butterfly no-arbitrage function g(k):
      g(k) = (1 - k * w'(k) / (2 * w(k)))^2 - (w'(k)^2 / 4) * (1 / w(k) + 0.25) + 0.5 * w''(k)
    Absence of static butterfly arbitrage requires g(k) >= 0 for all k in R.
    """
    a, b, rho, m, sigma = theta
    dk = k - m
    rad = np.sqrt(dk ** 2 + sigma ** 2)
    w = a + b * (rho * dk + rad)
    w_safe = np.maximum(1e-10, w)
    w_p = b * (rho + dk / rad)
    w_pp = b * (sigma ** 2) / (rad ** 3)
    term1 = (1.0 - (k * w_p) / (2.0 * w_safe)) ** 2
    term2 = 0.25 * (w_p ** 2) * (1.0 / w_safe + 0.25)
    term3 = 0.5 * w_pp
    return term1 - term2 + term3


def check_calendar_arbitrage(params_df: pd.DataFrame, k_grid: np.ndarray = None) -> pd.DataFrame:
    """
    Programmatically checks static calendar-spread no-arbitrage:
      w(k, T_{i+1}) - w(k, T_i) >= 0 across all consecutive maturities for each snapshot.
    """
    if k_grid is None:
        k_grid = np.linspace(-1.0, 0.5, 501)

    records = []
    for snap, grp in params_df.groupby("timestamp"):
        s_grp = grp.sort_values("dte").reset_index(drop=True)
        for i in range(len(s_grp) - 1):
            r1, r2 = s_grp.iloc[i], s_grp.iloc[i + 1]
            th1 = np.array([r1["a"], r1["b"], r1["rho"], r1["m"], r1["sigma"]])
            th2 = np.array([r2["a"], r2["b"], r2["rho"], r2["m"], r2["sigma"]])
            diff = svi_total_variance(k_grid, th2) - svi_total_variance(k_grid, th1)
            idx_min = int(np.argmin(diff))
            records.append({
                "timestamp": snap,
                "short_expiry": r1["expiry"],
                "short_dte": int(r1["dte"]),
                "long_expiry": r2["expiry"],
                "long_dte": int(r2["dte"]),
                "min_dw": float(diff[idx_min]),
                "k_at_min_dw": float(k_grid[idx_min]),
                "calendar_arb_free": bool(diff[idx_min] >= -1e-10),
            })
    return pd.DataFrame(records)


def fit_svi_surface(
    option_data: pd.DataFrame,
    snapshot_col: str = "timestamp",
    expiry_col: str = "expiry",
    strike_col: str = "strike",
    bid_iv_col: str = "bid_implied_volatility",
    mid_iv_col: str = "mid_implied_volatility",
    ask_iv_col: str = "ask_implied_volatility",
    forward_col: str = "forward",
    lambda_ridge: float = 5e-4,
    eta_bid_ask: float = 25.0,
    gamma_butterfly: float = 1.0,
    gamma_calendar: float = 10.0,
    fit_target: str = "iv",
    enforce_negative_skew: bool = True,
    use_scaled_ridge: bool = True,
    param_scales: np.ndarray = DEFAULT_PARAM_SCALES,
    global_k_grid: np.ndarray = None,
):
    """
    Fixed SVI calibrator:
      - Multi-start L-BFGS-B to avoid pathological local minima
      - Exact global minimum variance penalty w_min = a + b*sigma*sqrt(1 - rho^2) >= 1e-6
      - Roger Lee wing-slope penalty b*(1 + |rho|) <= 2.0
      - Global Gatheral-Jacquier butterfly density penalty g(k) >= 0 on [-2.0, +2.0]
      - Properly scaled total_variance mode (no flat max(1e-10, w) kink)
      - Dimensionless scaled temporal ridge penalty
      - Programmatic calendar monotonicity check returned in result dict
    """
    if global_k_grid is None:
        global_k_grid = np.linspace(-2.0, 2.0, 401)
    k_check_dense = np.linspace(-2.0, 2.0, 2001)

    df = option_data.copy()
    df["k"] = np.log(df[strike_col] / df[forward_col])

    expiry_order = df.groupby(expiry_col)["dte"].first().sort_values().index.tolist()
    snapshots = sorted(df[snapshot_col].unique())

    rho_upper = -0.05 if enforce_negative_skew else 0.999
    bounds = [
        (-0.5, 1.5),       # a
        (1e-5, 2.0),       # b >= 0
        (-0.999, rho_upper),  # rho (negative skew enforced for equity index smiles)
        (-0.5, 0.5),       # m
        (1e-3, 1.0),       # sigma > 0
    ]

    param_records = []
    fitted_chunks = []

    prev_expiry_theta = {}  # snapshot -> theta of immediately shorter expiry
    k_cal_grid = np.linspace(-1.0, 0.5, 151)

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

            atm_w = float(np.interp(0.0, k, w_mid)) if (k.min() <= 0 <= k.max()) else float(np.median(w_mid))

            # Build sensible multi-start initializations
            candidate_x0s = [
                np.array([max(1e-4, atm_w * 0.5), 0.10 * np.sqrt(T), -0.60, 0.0, 0.10]),
                np.array([max(1e-4, atm_w * 0.3), 0.25 * np.sqrt(T), -0.75, 0.02, 0.15]),
                np.array([max(1e-4, atm_w * 0.7), 0.08 * np.sqrt(T), -0.45, -0.02, 0.08]),
            ]
            if prev_theta is not None:
                candidate_x0s.insert(0, prev_theta.copy())

            def objective(theta):
                w_min = svi_min_total_variance(theta)
                # Smooth analytical penalty for non-positive global minimum variance
                w_min_viol = max(0.0, 1e-6 - w_min)
                neg_var_pen = 1e6 * (w_min_viol ** 2)

                # Roger Lee wing-slope bound b*(1 + |rho|) <= 2.0
                lee_val = theta[1] * (1.0 + abs(theta[2]))
                lee_pen = 1e3 * (max(0.0, lee_val - 2.0) ** 2)

                w_hat = svi_total_variance(k, theta)
                w_hat_floor = np.maximum(1e-10, w_hat)
                iv_hat = np.sqrt(w_hat_floor / T)

                if fit_target == "total_variance":
                    # Normalize variance residuals by 1 / (T * atm_w) so loss stays O(1e-4..1e-2)
                    # across both 7d and 356d expiries (fixes the 1/T^2 ill-conditioning collapse)
                    norm_sq = max(1e-10, (atm_w ** 2))
                    fit_err = np.mean(((w_hat - w_mid) ** 2) / norm_sq) * (atm_w / T)
                    below_bid = np.maximum(0.0, w_bid - w_hat)
                    above_ask = np.maximum(0.0, w_hat - w_ask)
                    ba_pen = eta_bid_ask * np.mean((below_bid ** 2 + above_ask ** 2) / norm_sq) * (atm_w / T)
                else:
                    fit_err = np.mean((iv_hat - iv_mid) ** 2)
                    below_bid = np.maximum(0.0, iv_bid - iv_hat)
                    above_ask = np.maximum(0.0, iv_hat - iv_ask)
                    ba_pen = eta_bid_ask * np.mean(below_bid ** 2 + above_ask ** 2)

                # Global Gatheral-Jacquier butterfly no-arbitrage penalty
                but_pen = 0.0
                if gamma_butterfly > 0:
                    g_global = svi_butterfly_g(global_k_grid, theta)
                    g_viol = np.maximum(0.0, 1e-3 - g_global)
                    but_pen = gamma_butterfly * float(np.sum(g_viol ** 2) + 10.0 * (np.max(g_viol) ** 2))

                # Sequential calendar-spread no-arbitrage penalty: w(k, T_i) >= w(k, T_{i-1})
                cal_pen = 0.0
                if gamma_calendar > 0 and snap in prev_expiry_theta:
                    w_prev = svi_total_variance(k_cal_grid, prev_expiry_theta[snap])
                    w_curr = svi_total_variance(k_cal_grid, theta)
                    cal_viol = np.maximum(0.0, w_prev - w_curr + 1e-5)
                    cal_pen = gamma_calendar * float(np.sum(cal_viol ** 2) + 10.0 * (np.max(cal_viol) ** 2))

                # Temporal ridge penalty (dimensionless when use_scaled_ridge=True)
                ridge_pen = 0.0
                if prev_theta is not None and lambda_ridge > 0:
                    diff = theta - prev_theta
                    if use_scaled_ridge:
                        diff = diff / param_scales
                    ridge_pen = lambda_ridge * float(np.sum(diff ** 2))

                return fit_err + ba_pen + ridge_pen + neg_var_pen + lee_pen + but_pen + cal_pen

            # When ridge regularization is active on subsequent snapshots, prefer warm start
            # but still check alternatives on the initial snapshot
            starts = candidate_x0s if (prev_theta is None or lambda_ridge == 0) else [candidate_x0s[0], candidate_x0s[1]]
            best_res = None
            for x0 in starts:
                x0_clipped = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
                res = minimize(
                    objective,
                    x0_clipped,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 1000, "ftol": 1e-13},
                )
                if best_res is None or res.fun < best_res.fun:
                    best_res = res

            theta_hat = best_res.x
            prev_theta = theta_hat.copy()
            prev_expiry_theta[snap] = theta_hat.copy()

            w_fit = np.maximum(1e-10, svi_total_variance(k, theta_hat))
            iv_fit = np.sqrt(w_fit / T)
            g_obs = svi_butterfly_g(k, theta_hat)
            g_dense = svi_butterfly_g(k_check_dense, theta_hat)
            idx_min_g = int(np.argmin(g_dense))

            sub["fitted_total_variance"] = w_fit
            sub["fitted_implied_volatility"] = iv_fit
            sub["iv_residual"] = iv_fit - iv_mid
            sub["w_residual"] = w_fit - w_mid
            sub["below_bid_iv"] = np.maximum(0.0, iv_bid - iv_fit)
            sub["above_ask_iv"] = np.maximum(0.0, iv_fit - iv_ask)
            sub["bid_ask_violation_bps"] = (sub["below_bid_iv"] + sub["above_ask_iv"]) * 10000.0
            sub["outside_bid_ask"] = sub["bid_ask_violation_bps"] > 0.5
            sub["butterfly_g"] = g_obs
            fitted_chunks.append(sub)

            rmse_bps = float(np.sqrt(np.mean((iv_fit - iv_mid) ** 2)) * 10000.0)
            mae_bps = float(np.mean(np.abs(iv_fit - iv_mid)) * 10000.0)
            r2_iv = float(r2_score(iv_mid, iv_fit)) if len(sub) > 2 else np.nan
            mean_viol_bps = float(np.mean(sub["bid_ask_violation_bps"]))
            viol_pct = float(np.mean(sub["outside_bid_ask"]) * 100.0)
            w_min_val = svi_min_total_variance(theta_hat)
            roger_lee = float(theta_hat[1] * (1.0 + abs(theta_hat[2])))
            lr = stats.linregress(k, (iv_fit - iv_mid) * 10000.0)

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
                "w_min": w_min_val,
                "rmse_iv_bps": rmse_bps,
                "mae_iv_bps": mae_bps,
                "r2_score": r2_iv,
                "mean_violation_bps": mean_viol_bps,
                "violation_rate_pct": viol_pct,
                "min_butterfly_g_obs": float(np.min(g_obs)),
                "min_butterfly_g_global": float(g_dense[idx_min_g]),
                "k_at_min_g_global": float(k_check_dense[idx_min_g]),
                "roger_lee_wing_bound": roger_lee,
                "residual_slope_pval": float(lr.pvalue),
            })

    params_df = pd.DataFrame(param_records)
    params_df["param_jump_l2"] = np.nan
    params_df["param_jump_l2_scaled"] = np.nan
    for exp, grp in params_df.groupby("expiry"):
        vecs = grp[["a", "b", "rho", "m", "sigma"]].values
        jumps_raw = [np.nan] + [float(np.linalg.norm(vecs[i] - vecs[i - 1])) for i in range(1, len(vecs))]
        jumps_scaled = [np.nan] + [float(np.linalg.norm((vecs[i] - vecs[i - 1]) / param_scales)) for i in range(1, len(vecs))]
        params_df.loc[grp.index, "param_jump_l2"] = jumps_raw
        params_df.loc[grp.index, "param_jump_l2_scaled"] = jumps_scaled

    fitted_data = pd.concat(fitted_chunks, ignore_index=True)
    calendar_df = check_calendar_arbitrage(params_df)

    summary_stats = {
        "fit_target": fit_target,
        "lambda_ridge": lambda_ridge,
        "eta_bid_ask": eta_bid_ask,
        "gamma_butterfly": gamma_butterfly,
        "mean_rmse_bps": float(params_df["rmse_iv_bps"].mean()),
        "mean_mae_bps": float(params_df["mae_iv_bps"].mean()),
        "mean_r2": float(params_df["r2_score"].mean()),
        "mean_violation_bps": float(params_df["mean_violation_bps"].mean()),
        "total_param_jump_l2": float(params_df["param_jump_l2"].sum()),
        "total_param_jump_l2_scaled": float(params_df["param_jump_l2_scaled"].sum()),
        "min_butterfly_g_obs": float(params_df["min_butterfly_g_obs"].min()),
        "min_butterfly_g_global": float(params_df["min_butterfly_g_global"].min()),
        "min_w_global": float(params_df["w_min"].min()),
        "max_roger_lee_bound": float(params_df["roger_lee_wing_bound"].max()),
        "calendar_arb_free_all": bool(calendar_df["calendar_arb_free"].all()),
        "min_calendar_dw": float(calendar_df["min_dw"].min()),
    }

    return {
        "params_df": params_df,
        "fitted_data": fitted_data,
        "calendar_df": calendar_df,
        "summary_stats": summary_stats,
    }


# =============================================================================
# 4. VISUALIZATION SUITE (7 CHARTS)
# =============================================================================
def generate_all_project_charts(res_unpen, res_ba, res_full, out_dir="output_charts"):
    os.makedirs(out_dir, exist_ok=True)
    fitted_full = res_full["fitted_data"]
    params_unpen = res_unpen["params_df"]
    params_full = res_full["params_df"]

    snap_target = "2026-10-09 16:14"
    snapshots = sorted(params_full["timestamp"].unique())
    expiries = params_full.groupby("expiry")["dte"].first().sort_values().index.tolist()

    # Chart 1: IV & Total Variance Smiles (16:14)
    fig, axes = plt.subplots(2, len(expiries), figsize=(22, 8.5), sharex=False)
    for idx, exp in enumerate(expiries):
        sub = fitted_full[(fitted_full["expiry"] == exp) & (fitted_full["timestamp"] == snap_target)].sort_values("k")
        ax_iv = axes[0, idx]
        ax_iv.fill_between(sub["k"], sub["bid_implied_volatility"] * 100, sub["ask_implied_volatility"] * 100, color="lightgray", alpha=0.6, label="Bid-Ask IV Band")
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

    plt.suptitle(f"SPX Market Smiles vs. Fixed SVI Curves (Snapshot: {snap_target})", fontsize=14, y=1.02)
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
        axes[1, j].set_title(f"Fixed Regularized: {p}")
        axes[1, j].set_xlabel("Snapshot Time")

    axes[0, 0].set_ylabel("Parameter Value (λ=0)")
    axes[1, 0].set_ylabel("Parameter Value (Scaled Ridge)")
    axes[0, -1].legend(title="Expiry", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.suptitle("SVI Parameter Stability: Unpenalized vs. Fixed Globally No-Arbitrage Regularized", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_parameter_evolution_comparison.png"), bbox_inches="tight")
    plt.close()

    # Chart 3: Residuals & Bid-Ask Violation Corridor
    fig, axes = plt.subplots(1, len(expiries), figsize=(22, 4.5), sharey=False)
    for idx, exp in enumerate(expiries):
        sub = fitted_full[(fitted_full["expiry"] == exp) & (fitted_full["timestamp"] == snap_target)].sort_values("k")
        half_spread_bps = 0.5 * (sub["ask_implied_volatility"] - sub["bid_implied_volatility"]) * 10000.0
        res_bps = sub["iv_residual"] * 10000.0
        axes[idx].fill_between(sub["k"], -half_spread_bps, half_spread_bps, color="lightgreen", alpha=0.4, label="±Half Bid-Ask Spread")
        axes[idx].scatter(sub["k"], res_bps, c=sub["outside_bid_ask"].map({True: "red", False: "navy"}), s=12, alpha=0.7)
        axes[idx].axhline(0, color="black", lw=1, ls="--")
        axes[idx].set_title(f"{exp} Residuals")
        axes[idx].set_xlabel("Log-Moneyness k")
        if idx == 0:
            axes[idx].set_ylabel("IV Residual (Fitted - Mid, bps)")
            axes[idx].legend(fontsize=8)

    plt.suptitle(f"Fixed SVI Calibration Residuals vs. Bid-Ask Corridor ({snap_target})", fontsize=13, y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_residuals_and_bid_ask_violations.png"), bbox_inches="tight")
    plt.close()

    # Chart 4: Heatmap of Fitting Errors
    piv_rmse = params_full.pivot(index="expiry", columns="timestamp", values="rmse_iv_bps").loc[expiries]
    plt.figure(figsize=(8, 5))
    sns.heatmap(piv_rmse, annot=True, fmt=".2f", cmap="YlOrRd", cbar_kws={"label": "RMSE (bps of IV)"})
    plt.title("Fixed Calibration Error Heatmap (RMSE in bps)")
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
    ax1.scatter(sub_3d["k"], sub_3d["dte"], sub_3d["mid_implied_volatility"] * 100.0, c=sub_3d["mid_implied_volatility"] * 100.0, cmap="viridis", s=8, alpha=0.8)
    ax1.set_title(f"3D Market Mid IV Surface ({snap_target})")
    ax1.set_xlabel("Log-Moneyness k")
    ax1.set_ylabel("DTE")
    ax1.set_zlabel("IV (%)")
    ax1.view_init(elev=25, azim=-135)

    ax2 = fig.add_subplot(122, projection="3d")
    surf = ax2.plot_surface(K_mesh, T_mesh, IV_surface, cmap="plasma", alpha=0.88, edgecolor="none")
    ax2.scatter(sub_3d["k"], sub_3d["dte"], sub_3d["mid_implied_volatility"] * 100.0, color="black", s=4, alpha=0.35)
    ax2.set_title(f"3D Fixed SVI Surface ({snap_target})")
    ax2.set_xlabel("Log-Moneyness k")
    ax2.set_ylabel("DTE")
    ax2.set_zlabel("IV (%)")
    ax2.view_init(elev=25, azim=-135)
    fig.colorbar(surf, ax=ax2, shrink=0.5, pad=0.1, label="Fitted IV (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "5_3d_volatility_surfaces.png"), bbox_inches="tight")
    plt.close()

    # Chart 6: Global Static No-Arbitrage Verification on extended k in [-1.0, +1.0]
    fig, (ax_cal, ax_but) = plt.subplots(1, 2, figsize=(16, 5.5))
    k_dense = np.linspace(-1.0, 1.0, 400)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for idx, (_, row_p) in enumerate(p_snap.iterrows()):
        theta = [row_p["a"], row_p["b"], row_p["rho"], row_p["m"], row_p["sigma"]]
        w_curve = svi_total_variance(k_dense, theta)
        g_curve = svi_butterfly_g(k_dense, theta)
        label_str = f"{row_p['expiry']} ({int(row_p['dte'])}d)"
        ax_cal.plot(k_dense, w_curve, lw=2.2, color=colors[idx], label=label_str)
        ax_but.plot(k_dense, g_curve, lw=2.2, color=colors[idx], label=f"{label_str} (global min g={row_p['min_butterfly_g_global']:.3f})")

    ax_cal.set_title("Global Calendar Check: Total Variance w(k, T)")
    ax_cal.set_xlabel("Log-Moneyness k = ln(K/F)")
    ax_cal.set_ylabel("Total Implied Variance w(k, T)")
    ax_cal.legend(title="Expiry (DTE)")

    ax_but.axhline(0.0, color="crimson", ls="--", lw=1.5, label="No-Arbitrage Boundary g(k) = 0")
    ax_but.set_title("Global Butterfly Check: g(k) ≥ 0 on k ∈ [-1.0, +1.0]")
    ax_but.set_xlabel("Log-Moneyness k = ln(K/F)")
    ax_but.set_ylabel("Butterfly Function g(k)")
    ax_but.legend(title="Expiry (Global Min g(k))", fontsize=8.5)

    plt.suptitle(f"Extended Static No-Arbitrage Verification ({snap_target})", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "6_static_arbitrage_diagnostics.png"), bbox_inches="tight")
    plt.close()

    # Chart 7: All 15 Smiles Grid Comparing Unpenalized, Bid-Ask, and Fixed Regularized
    fig, axes = plt.subplots(len(snapshots), len(expiries), figsize=(22, 11.5), sharex=False)
    for row_idx, snap in enumerate(snapshots):
        for col_idx, exp in enumerate(expiries):
            ax = axes[row_idx, col_idx]
            sub_u = res_unpen["fitted_data"][(res_unpen["fitted_data"]["expiry"] == exp) & (res_unpen["fitted_data"]["timestamp"] == snap)].sort_values("k")
            sub_b = res_ba["fitted_data"][(res_ba["fitted_data"]["expiry"] == exp) & (res_ba["fitted_data"]["timestamp"] == snap)].sort_values("k")
            sub_f = res_full["fitted_data"][(res_full["fitted_data"]["expiry"] == exp) & (res_full["fitted_data"]["timestamp"] == snap)].sort_values("k")

            ax.fill_between(sub_f["k"], sub_f["bid_implied_volatility"] * 100, sub_f["ask_implied_volatility"] * 100, color="lightgray", alpha=0.65, label="Bid-Ask Band")
            ax.scatter(sub_f["k"], sub_f["mid_implied_volatility"] * 100, s=8, color="black", alpha=0.45, label="Market Mid IV")
            ax.plot(sub_u["k"], sub_u["fitted_implied_volatility"] * 100, color="royalblue", ls="--", lw=1.4, label="Unpenalized")
            ax.plot(sub_b["k"], sub_b["fitted_implied_volatility"] * 100, color="darkorange", ls=":", lw=1.6, label="Bid-Ask Only")
            ax.plot(sub_f["k"], sub_f["fitted_implied_volatility"] * 100, color="crimson", lw=1.8, label="Fixed Full Reg")

            short_snap = snap.split(" ")[1]
            ax.set_title(f"{exp} @ {short_snap} (N={len(sub_f)})", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"Snap {short_snap}\nImplied Vol (%)")
            if row_idx == len(snapshots) - 1:
                ax.set_xlabel("Log-Moneyness k")
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=7, loc="upper right")

    plt.suptitle("Complete 15-Slice Fixed SVI Comparison", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "7_all_15_smiles_model_comparison.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    if not os.path.isdir(DATA_DIR):
        DATA_DIR = "."
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output_fixed") if os.path.isdir(os.path.join(PROJECT_ROOT, "data")) else "output_fixed"
    CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print(f"1. Loading Bloomberg OMON CSV files from: {DATA_DIR}")
    quotes_df, provenance_df = load_and_clean_bloomberg_folders(base_dir=DATA_DIR)
    provenance_df.to_csv(os.path.join(OUTPUT_DIR, "data_provenance_table_fixed.csv"), index=False)
    quotes_df.to_csv(os.path.join(OUTPUT_DIR, "cleaned_spx_option_chain_quotes_fixed.csv"), index=False)
    print(f"   Loaded {len(quotes_df)} clean OTM quotes across {len(provenance_df)} files.")

    print("2. Fitting Fixed Unpenalized, Bid-Ask, Full IV-Space, and Total-Variance-Space SVI models...")
    res_unpen = fit_svi_surface(quotes_df, lambda_ridge=0.0, eta_bid_ask=0.0, fit_target="iv")
    res_ba = fit_svi_surface(quotes_df, lambda_ridge=0.0, eta_bid_ask=25.0, fit_target="iv")
    res_full = fit_svi_surface(quotes_df, lambda_ridge=5e-4, eta_bid_ask=25.0, fit_target="iv")
    res_w = fit_svi_surface(quotes_df, lambda_ridge=5e-4, eta_bid_ask=25.0, fit_target="total_variance")

    res_full["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_full_regularized_fixed.csv"), index=False)
    res_full["calendar_df"].to_csv(os.path.join(OUTPUT_DIR, "calendar_no_arbitrage_check_fixed.csv"), index=False)
    res_w["params_df"].to_csv(os.path.join(OUTPUT_DIR, "svi_parameters_total_variance_mode_fixed.csv"), index=False)

    print("\n3. Fixed Model Summary Comparison:")
    for label, res in [
        ("Unpenalized (IV)", res_unpen),
        ("Bid-Ask Only (IV)", res_ba),
        ("Full Fixed (IV)", res_full),
        ("Full Fixed (Total Var)", res_w),
    ]:
        s = res["summary_stats"]
        print(
            f"   {label:24s} | RMSE={s['mean_rmse_bps']:5.2f} bps | R2={s['mean_r2']:.5f} | "
            f"Viol={s['mean_violation_bps']:4.2f} bps | Jump(raw/scaled)={s['total_param_jump_l2']:.4f}/{s['total_param_jump_l2_scaled']:.4f} | "
            f"min_g(obs/global)={s['min_butterfly_g_obs']:+.4f}/{s['min_butterfly_g_global']:+.4f} | "
            f"CalOK={s['calendar_arb_free_all']} (min_dw={s['min_calendar_dw']:+.5f})"
        )

    print(f"\n4. Generating all 7 charts in: {CHARTS_DIR}")
    generate_all_project_charts(res_unpen, res_ba, res_full, out_dir=CHARTS_DIR)
    print(f"Complete! Fixed outputs saved in: {OUTPUT_DIR}")