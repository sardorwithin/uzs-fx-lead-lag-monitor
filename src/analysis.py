"""Econometric analysis pipeline for the UZS FX & Commodities Lead-Lag Monitor.

Implements:
1. Strict chronological 70/30 In-Sample (IS) vs. Out-of-Sample (OOS) split.
2. Quote-direction alignment: benchmarks use USD/AUD (1 / AUDUSD) so that
   both USD/UZS and USD/AUD share the exact same direction rule:
   (up = weaker local FX vs. USD).
3. AR(1) pre-whitening (Haugh 1976) fitted strictly on In-Sample observations
   to avoid look-ahead leakage and remove serial persistence from managed FX.
4. Cross-Correlation Function (CCF) for k = 0..MAX_CCF_LAG computed on BOTH
   pre-whitened residuals (default) and raw log returns, with:
   - Exact two-sided Student-t p-values per lag
   - Benjamini-Hochberg (BH) FDR-adjusted p-values across all 21 lags
   - Joint Haugh-Box / Ljung-Box Portmanteau Q(1..20) chi-squared test
   - Sign-split peak reporting (strongest positive vs. strongest negative lag)
   - Non-synchronous close artifact detection (k=1 spike vs. muted k=0)
5. Bidirectional Granger causality tests (maxlag = MAX_GRANGER_LAG) with BH-FDR
   adjustment across tested lags. Note: VAR Granger regressions natively control
   for autoregressive lags 1..k of the dependent variable.
6. 2-state Gaussian HMM regime classifier (IS-fitted, full decoded) with
   bounded probability formatting (never displaying hard 0.0% or 100.0%).
7. Rolling 60-day beta and correlation of USD/UZS vs. Gold and DXY.
8. CBU Sterilization Coefficient helper and optional manual CSV hook.
9. Morning Desk Note JSON payload sanitized against NaN/Infinity.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

from src.config import (
    ADF_SUMMARY_PATH,
    ALIGNED_MACRO_PATH,
    ANALYSIS_RESULTS_PATH,
    IN_SAMPLE_RATIO,
    MAX_CCF_LAG,
    MAX_GRANGER_LAG,
    PROCESSED_DIR,
    ROLLING_WINDOW,
    STERILIZATION_CSV_PATH,
    VOL_WINDOW,
)

LOGGER = logging.getLogger(__name__)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj


def _round_or_none(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def format_prob_pct(prob: float | None) -> str:
    """Format probability without false certainty (never 0.0% or 100.0%)."""
    if prob is None or not math.isfinite(float(prob)):
        return "n/a"
    p = float(prob)
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p * 100.0:.1f}%"


def _bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Apply Benjamini-Hochberg FDR adjustment across non-null p-values."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    if not valid_idx:
        return out
    arr = np.clip(np.array([p_values[i] for i in valid_idx], dtype=float), 0.0, 1.0)
    if hasattr(stats, "false_discovery_control"):
        q_arr = stats.false_discovery_control(arr, method="bh")
    else:
        # Step-up BH fallback
        m = len(arr)
        order = np.argsort(arr)
        ranked = arr[order]
        q_ranked = np.empty(m, dtype=float)
        running_min = 1.0
        for rank_idx in range(m - 1, -1, -1):
            val = ranked[rank_idx] * m / (rank_idx + 1)
            running_min = min(running_min, val)
            q_ranked[rank_idx] = running_min
        q_arr = np.empty(m, dtype=float)
        q_arr[order] = np.clip(q_ranked, 0.0, 1.0)

    for pos, q_val in zip(valid_idx, q_arr):
        out[pos] = round(float(q_val), 6)
    return out


def prewhiten_ar1(
    series_all: pd.Series,
    is_mask: pd.Series,
) -> tuple[pd.Series, dict[str, Any]]:
    """Fit univariate OLS AR(1) strictly on IS observations and return residuals.

    Model: r_t = alpha + phi * r_{t-1} + eps_t
    Residual eps_hat_t is defined across the full sample using IS parameters
    so that OOS residuals carry zero look-ahead parameter leakage.
    """
    s = pd.to_numeric(series_all, errors="coerce")
    s_is = s.loc[is_mask]
    x_is = s_is.iloc[:-1].to_numpy(dtype=float)
    y_is = s_is.iloc[1:].to_numpy(dtype=float)

    valid = np.isfinite(x_is) & np.isfinite(y_is)
    x_is = x_is[valid]
    y_is = y_is[valid]

    if len(x_is) < 10 or np.var(x_is, ddof=1) == 0.0:
        return s.copy(), {
            "alpha": 0.0,
            "phi": 0.0,
            "r2_is": 0.0,
            "resid_std_is": _round_or_none(s_is.std(ddof=1), 6),
            "n_is": int(len(x_is)),
        }

    phi = float(np.cov(x_is, y_is, ddof=1)[0, 1] / np.var(x_is, ddof=1))
    alpha = float(y_is.mean() - phi * x_is.mean())
    y_hat_is = alpha + phi * x_is
    resid_is = y_is - y_hat_is
    ss_res = float(np.sum(resid_is**2))
    ss_tot = float(np.sum((y_is - y_is.mean()) ** 2))
    r2_is = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    resid_all = s - (alpha + phi * s.shift(1))
    meta = {
        "alpha": _round_or_none(alpha, 8),
        "phi": _round_or_none(phi, 4),
        "r2_is": _round_or_none(r2_is, 4),
        "resid_std_is": _round_or_none(np.std(resid_is, ddof=1), 6),
        "n_is": int(len(x_is)),
    }
    return resid_all, meta


def compute_ccf(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    max_lag: int = MAX_CCF_LAG,
) -> dict[str, Any]:
    """Compute Corr(x_t, y_{t+k}) for k = 0..max_lag with exact t-test p-values,
    Benjamini-Hochberg FDR adjustment, joint Haugh-Box Q(1..20), sign-split
    breaches, and non-synchronous close artifact detection.
    """
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    n_obs = int(pd.concat([x, y], axis=1).dropna().shape[0])
    conf_band = 1.96 / math.sqrt(n_obs) if n_obs > 0 else None

    lags = list(range(max_lag + 1))
    corrs: list[float | None] = []
    n_by_lag: list[int] = []
    raw_pvals: list[float | None] = []

    for k in lags:
        pair = pd.concat([x, y.shift(-k)], axis=1).dropna()
        nk = int(len(pair))
        n_by_lag.append(nk)
        if nk < 5:
            corrs.append(None)
            raw_pvals.append(None)
            continue
        r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        if not math.isfinite(r):
            corrs.append(None)
            raw_pvals.append(None)
            continue
        r_clipped = max(min(r, 0.999999), -0.999999)
        t_stat = r_clipped * math.sqrt((nk - 2) / (1.0 - r_clipped * r_clipped))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=nk - 2))
        corrs.append(round(r, 6))
        raw_pvals.append(round(p_val, 6))

    fdr_pvals = _bh_adjust(raw_pvals)

    # Joint Haugh-Box / Ljung-Box portmanteau statistic over lags 1..max_lag
    lb_terms = [
        (corrs[k] ** 2) / (n_obs - k)
        for k in range(1, max_lag + 1)
        if corrs[k] is not None and n_obs > k
    ]
    if lb_terms and n_obs > max_lag:
        q_stat = float(n_obs * (n_obs + 2) * sum(lb_terms))
        q_df = len(lb_terms)
        q_pval = float(stats.chi2.sf(q_stat, df=q_df))
    else:
        q_stat, q_df, q_pval = None, 0, None

    valid_entries = [
        (lag, c, rp, fp)
        for lag, c, rp, fp in zip(lags, corrs, raw_pvals, fdr_pvals)
        if c is not None
    ]

    if valid_entries:
        peak_lag, peak_corr, peak_raw_p, peak_fdr_p = max(
            valid_entries, key=lambda item: abs(item[1])
        )
        pos_entries = [e for e in valid_entries if e[1] > 0]
        neg_entries = [e for e in valid_entries if e[1] < 0]
        if pos_entries:
            mp_lag, mp_corr, mp_rp, mp_fp = max(pos_entries, key=lambda item: item[1])
        else:
            mp_lag, mp_corr, mp_rp, mp_fp = None, None, None, None
        if neg_entries:
            mn_lag, mn_corr, mn_rp, mn_fp = min(neg_entries, key=lambda item: item[1])
        else:
            mn_lag, mn_corr, mn_rp, mn_fp = None, None, None, None
        fdr_entries = [e for e in valid_entries if e[3] is not None]
        if fdr_entries:
            mf_lag, _, _, mf_p = min(fdr_entries, key=lambda item: item[3])
        else:
            mf_lag, mf_p = None, None
    else:
        peak_lag = peak_corr = peak_raw_p = peak_fdr_p = None
        mp_lag = mp_corr = mp_rp = mp_fp = None
        mn_lag = mn_corr = mn_rp = mn_fp = None
        mf_lag = mf_p = None

    bartlett_breaches = []
    if conf_band is not None:
        for lag, c, rp, fp in valid_entries:
            if abs(c) > conf_band:
                bartlett_breaches.append(
                    {
                        "lag": int(lag),
                        "corr": c,
                        "raw_p": rp,
                        "fdr_p": fp,
                        "fdr_sig": bool(fp is not None and fp < 0.05),
                    }
                )

    fdr_sig_lags = [
        int(lag) for lag, _, _, fp in valid_entries if fp is not None and fp < 0.05
    ]

    if fdr_sig_lags:
        status = "Confirmed (FDR < 5%)"
    elif q_pval is not None and q_pval < 0.05:
        status = "Jointly Sig. (Q p < 5%)"
    else:
        status = "Noisy / Insignificant"

    # Non-synchronous close artifact detector: sharp k=1 breach while k=0 is muted
    k0_c = corrs[0] if len(corrs) > 0 else None
    k1_c = corrs[1] if len(corrs) > 1 else None
    nonsync_detected = bool(
        conf_band is not None
        and k0_c is not None
        and k1_c is not None
        and abs(k1_c) > conf_band
        and abs(k1_c) >= 2.0 * abs(k0_c)
    )
    nonsync_msg = (
        f"k=1 ({k1_c:+.3f}) breaches 95% band while k=0 ({k0_c:+.3f}) is muted — "
        "likely non-synchronous close cutoff (COMEX GC=F vs. FX fixing timestamp)."
        if nonsync_detected
        else ""
    )

    return {
        "lags": lags,
        "correlations": corrs,
        "n_obs": n_obs,
        "n_by_lag": n_by_lag,
        "conf_band_95": _round_or_none(conf_band, 6),
        "raw_p_values": raw_pvals,
        "fdr_p_values": fdr_pvals,
        "joint_q_stat": _round_or_none(q_stat, 4),
        "joint_q_df": q_df,
        "joint_q_p_value": _round_or_none(q_pval, 6),
        "peak_lag": peak_lag,
        "peak_corr": peak_corr,
        "peak_raw_p": peak_raw_p,
        "peak_fdr_p": peak_fdr_p,
        "peak_fdr_sig": bool(peak_fdr_p is not None and peak_fdr_p < 0.05),
        "max_pos_lag": mp_lag,
        "max_pos_corr": mp_corr,
        "max_pos_raw_p": mp_rp,
        "max_pos_fdr_p": mp_fp,
        "max_pos_fdr_sig": bool(mp_fp is not None and mp_fp < 0.05),
        "max_neg_lag": mn_lag,
        "max_neg_corr": mn_corr,
        "max_neg_raw_p": mn_rp,
        "max_neg_fdr_p": mn_fp,
        "max_neg_fdr_sig": bool(mn_fp is not None and mn_fp < 0.05),
        "min_fdr_lag": mf_lag,
        "min_fdr_p_value": mf_p,
        "bartlett_breaches": bartlett_breaches,
        "fdr_significant_lags": fdr_sig_lags,
        "status": status,
        "nonsync_close_warning": {
            "detected": nonsync_detected,
            "k0_corr": k0_c,
            "k1_corr": k1_c,
            "message": nonsync_msg,
        },
    }


def compute_granger(
    df: pd.DataFrame,
    predictor_col: str,
    target_col: str,
    max_lag: int = MAX_GRANGER_LAG,
) -> dict[str, Any]:
    """Run Granger causality test: does predictor_col Granger-cause target_col?

    statsmodels expects columns ordered as [target, predictor].
    Also applies BH-FDR adjustment across tested lags 1..effective_max_lag.
    """
    data = df[[target_col, predictor_col]].dropna()
    n_obs = int(len(data))
    effective_max_lag = min(max_lag, max(1, (n_obs - 10) // 4))
    if n_obs <= effective_max_lag + 10:
        return {
            "n_obs": n_obs,
            "max_lag": effective_max_lag,
            "min_p_value": None,
            "min_fdr_p_value": None,
            "best_lag": None,
            "f_stat_at_best_lag": None,
            "significant_5pct": None,
            "fdr_significant_5pct": None,
            "p_values_by_lag": {},
            "fdr_p_values_by_lag": {},
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(data.to_numpy(dtype=float), maxlag=effective_max_lag)

    p_list: list[float | None] = []
    p_by_lag: dict[str, float | None] = {}
    f_by_lag: dict[str, float | None] = {}
    best_lag: int | None = None
    min_p = float("inf")
    best_f: float | None = None

    for lag in range(1, effective_max_lag + 1):
        f_stat, p_val, _, _ = res[lag][0]["ssr_ftest"]
        f_val = _round_or_none(f_stat, 4)
        p_rounded = _round_or_none(p_val, 6)
        p_list.append(p_rounded)
        p_by_lag[str(lag)] = p_rounded
        f_by_lag[str(lag)] = f_val
        if p_rounded is not None and p_rounded < min_p:
            min_p = p_rounded
            best_lag = lag
            best_f = f_val

    fdr_list = _bh_adjust(p_list)
    fdr_by_lag = {str(lag): fp for lag, fp in zip(range(1, effective_max_lag + 1), fdr_list)}
    valid_fdr = [fp for fp in fdr_list if fp is not None]
    min_fdr_p = min(valid_fdr) if valid_fdr else None

    return {
        "n_obs": n_obs,
        "max_lag": effective_max_lag,
        "min_p_value": min_p if math.isfinite(min_p) else None,
        "min_fdr_p_value": min_fdr_p,
        "best_lag": best_lag,
        "f_stat_at_best_lag": best_f,
        "significant_5pct": bool(min_p < 0.05) if math.isfinite(min_p) else None,
        "fdr_significant_5pct": bool(min_fdr_p is not None and min_fdr_p < 0.05),
        "p_values_by_lag": p_by_lag,
        "fdr_p_values_by_lag": fdr_by_lag,
    }


def fit_hmm_regimes(
    df: pd.DataFrame,
    split_date: str,
    vol_window: int = VOL_WINDOW,
) -> dict[str, Any]:
    """Fit 2-state Gaussian HMM on IS rolling vol & abs return; decode full timeline.

    States are deterministically ordered so:
      0 = Managed / Low-Vol (lower mean realized volatility)
      1 = Shock-Absorbing / High-Vol (higher mean realized volatility)
    """
    feat = pd.DataFrame(index=df.index)
    feat["date"] = df["date"].astype(str)
    feat["ret_usd_uzs"] = pd.to_numeric(df["ret_usd_uzs"], errors="coerce")
    feat["realized_vol"] = feat["ret_usd_uzs"].rolling(vol_window).std()
    feat["mean_abs_ret"] = feat["ret_usd_uzs"].abs().rolling(vol_window).mean()
    feat = feat.dropna(subset=["realized_vol", "mean_abs_ret"]).reset_index(drop=True)

    is_mask = feat["date"] <= split_date
    if int(is_mask.sum()) < 30:
        raise ValueError(
            f"Insufficient in-sample rows ({int(is_mask.sum())}) to fit 2-state HMM."
        )

    raw_cols = ["realized_vol", "mean_abs_ret"]
    x_all = feat[raw_cols].to_numpy(dtype=float)
    x_is = feat.loc[is_mask, raw_cols].to_numpy(dtype=float)

    # Fit standardization strictly on in-sample observations to avoid leakage
    mu = x_is.mean(axis=0)
    sigma = x_is.std(axis=0)
    sigma = np.where(sigma == 0.0, 1.0, sigma)

    x_is_scaled = (x_is - mu) / sigma
    x_all_scaled = (x_all - mu) / sigma

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GaussianHMM(
            n_components=2,
            covariance_type="full",
            random_state=42,
            n_iter=200,
        )
        model.fit(x_is_scaled)

    raw_states = model.predict(x_all_scaled)
    raw_probs = model.predict_proba(x_all_scaled)

    state_vol_means = {}
    for s in (0, 1):
        mask = raw_states == s
        state_vol_means[s] = (
            float(feat.loc[mask, "realized_vol"].mean()) if mask.any() else float("inf")
        )

    if state_vol_means[0] <= state_vol_means[1]:
        remap = {0: 0, 1: 1}
        order = [0, 1]
    else:
        remap = {0: 1, 1: 0}
        order = [1, 0]

    states = [int(remap[s]) for s in raw_states]
    prob_high_vol = [round(float(p), 6) for p in raw_probs[:, order[1]]]
    label_map = {
        0: "Managed / Low-Vol",
        1: "Shock-Absorbing / High-Vol",
    }
    labels = [label_map[s] for s in states]

    transmat = model.transmat_[np.ix_(order, order)]

    state_stats: dict[str, dict[str, Any]] = {}
    states_arr = np.array(states)
    for sid in (0, 1):
        m = states_arr == sid
        count = int(m.sum())
        mean_daily_vol = float(feat.loc[m, "realized_vol"].mean()) if count > 0 else None
        mean_abs = float(feat.loc[m, "mean_abs_ret"].mean()) if count > 0 else None
        ann_vol = mean_daily_vol * math.sqrt(252) if mean_daily_vol is not None else None
        state_stats[str(sid)] = {
            "label": label_map[sid],
            "count_days": count,
            "share_pct": round(100.0 * count / len(states), 2) if states else 0.0,
            "mean_daily_vol": _round_or_none(mean_daily_vol, 6),
            "annualized_vol_pct": _round_or_none(
                ann_vol * 100.0 if ann_vol is not None else None, 2
            ),
            "mean_abs_ret": _round_or_none(mean_abs, 6),
        }

    return {
        "vol_window": vol_window,
        "features": raw_cols,
        "converged": bool(model.monitor_.converged),
        "n_obs_total": len(states),
        "n_obs_is_fit": int(is_mask.sum()),
        "state_labels": {str(k): v for k, v in label_map.items()},
        "state_stats": state_stats,
        "transition_matrix": [
            [_round_or_none(v, 4) for v in row] for row in transmat.tolist()
        ],
        "timeline": {
            "dates": feat["date"].tolist(),
            "states": states,
            "regime_labels": labels,
            "prob_high_vol": prob_high_vol,
            "realized_vol": [_round_or_none(v, 6) for v in feat["realized_vol"].tolist()],
        },
    }


def compute_rolling_metrics(
    df: pd.DataFrame,
    window: int = ROLLING_WINDOW,
) -> dict[str, Any]:
    """Compute rolling 60-day beta and correlation of ret_usd_uzs vs ret_gold & ret_dxy."""
    y = pd.to_numeric(df["ret_usd_uzs"], errors="coerce")
    dates = df["date"].astype(str).tolist()

    def _pair_metrics(x_col: str) -> tuple[list[float | None], list[float | None]]:
        x = pd.to_numeric(df[x_col], errors="coerce")
        cov = y.rolling(window).cov(x)
        var = x.rolling(window).var()
        beta = cov / var.replace(0.0, np.nan)
        corr = y.rolling(window).corr(x)
        return (
            [_round_or_none(v, 6) for v in beta.tolist()],
            [_round_or_none(v, 6) for v in corr.tolist()],
        )

    gold_beta, gold_corr = _pair_metrics("ret_gold")
    dxy_beta, dxy_corr = _pair_metrics("ret_dxy")

    return {
        "window": window,
        "dates": dates,
        "gold_beta": gold_beta,
        "gold_corr": gold_corr,
        "dxy_beta": dxy_beta,
        "dxy_corr": dxy_corr,
    }


def compute_sterilization_coefficient(
    usd_sold_mn: float,
    gold_purchased_uzs_bn: float,
    avg_usd_uzs_rate: float,
) -> dict[str, Any]:
    """Compute CBU Sterilization Coefficient S = USD Sold / Gold Purchased (USD equiv)."""
    if usd_sold_mn < 0:
        raise ValueError("usd_sold_mn must be non-negative.")
    if gold_purchased_uzs_bn <= 0:
        raise ValueError("gold_purchased_uzs_bn must be strictly positive.")
    if avg_usd_uzs_rate <= 0:
        raise ValueError("avg_usd_uzs_rate must be strictly positive.")

    gold_purchased_usd_mn = (gold_purchased_uzs_bn * 1_000.0) / avg_usd_uzs_rate
    coeff = usd_sold_mn / gold_purchased_usd_mn
    return {
        "usd_sold_mn": round(float(usd_sold_mn), 2),
        "gold_purchased_uzs_bn": round(float(gold_purchased_uzs_bn), 2),
        "avg_usd_uzs_rate": round(float(avg_usd_uzs_rate), 2),
        "gold_purchased_usd_mn": round(float(gold_purchased_usd_mn), 2),
        "sterilization_coefficient": round(float(coeff), 4),
    }


def load_sterilization_proxy(csv_path: Path = STERILIZATION_CSV_PATH) -> dict[str, Any]:
    """Optional manual/Open Data CSV hook for CBU sterilization figures."""
    if not csv_path.exists():
        return {
            "status": "placeholder",
            "source_path": str(csv_path.name),
            "note": (
                "CBU sterilization/gold-purchase tables require periodic manual download from "
                "CBU Open Data. Place CSV at data/raw/cbu_sterilization.csv with columns "
                "[period, usd_sold_mn, gold_purchased_uzs_bn, avg_usd_uzs_rate] to populate."
            ),
            "formula": "S = USD_Sold / (Gold_Purchased_UZS / Avg_USD_UZS)",
            "records": [],
        }

    df = pd.read_csv(csv_path)
    required = {"period", "usd_sold_mn", "gold_purchased_uzs_bn", "avg_usd_uzs_rate"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Sterilization CSV missing required columns: {sorted(missing)}")

    records = []
    for row in df.to_dict(orient="records"):
        calc = compute_sterilization_coefficient(
            usd_sold_mn=float(row["usd_sold_mn"]),
            gold_purchased_uzs_bn=float(row["gold_purchased_uzs_bn"]),
            avg_usd_uzs_rate=float(row["avg_usd_uzs_rate"]),
        )
        calc["period"] = str(row["period"])
        records.append(calc)

    return {
        "status": "loaded",
        "source_path": str(csv_path.name),
        "note": "Computed from CBU Open Data CSV export.",
        "formula": "S = USD_Sold / (Gold_Purchased_UZS / Avg_USD_UZS)",
        "records": records,
    }


def _last_valid(values: list[float | None]) -> float | None:
    for v in reversed(values):
        if v is not None:
            return v
    return None


def run_analysis(
    aligned_path: Path = ALIGNED_MACRO_PATH,
    adf_path: Path = ADF_SUMMARY_PATH,
    output_path: Path = ANALYSIS_RESULTS_PATH,
) -> dict[str, Any]:
    """Run complete econometric suite and write analysis_results.json."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(aligned_path).sort_values("date").reset_index(drop=True)
    adf_summary = json.loads(adf_path.read_text(encoding="utf-8")) if adf_path.exists() else {}

    # Backfill ret_usdaud defensively if called against an older parquet file
    if "ret_usdaud" not in df.columns:
        df["usdaud"] = 1.0 / pd.to_numeric(df["audusd"], errors="coerce")
        df["ret_usdaud"] = -pd.to_numeric(df["ret_audusd"], errors="coerce")

    core_ret_cols = ["ret_usd_uzs", "ret_gold", "ret_dxy", "ret_brent", "ret_usdaud"]
    ret_df = df.dropna(subset=core_ret_cols).reset_index(drop=True)

    # Strict chronological 70/30 split
    split_idx = int(len(ret_df) * IN_SAMPLE_RATIO)
    is_mask = pd.Series(ret_df.index < split_idx, index=ret_df.index)
    df_is = ret_df.iloc[:split_idx].reset_index(drop=True)
    df_oos = ret_df.iloc[split_idx:].reset_index(drop=True)

    split_meta = {
        "in_sample_ratio": IN_SAMPLE_RATIO,
        "total_n": int(len(ret_df)),
        "split_index": split_idx,
        "split_date": str(df_is["date"].iloc[-1]),
        "is_start": str(df_is["date"].iloc[0]),
        "is_end": str(df_is["date"].iloc[-1]),
        "is_n": int(len(df_is)),
        "oos_start": str(df_oos["date"].iloc[0]),
        "oos_end": str(df_oos["date"].iloc[-1]),
        "oos_n": int(len(df_oos)),
    }

    # AR(1) pre-whitening fitted strictly on IS observations
    pw_meta: dict[str, dict[str, Any]] = {}
    pw_df = ret_df[["date"]].copy()
    for col in core_ret_cols:
        resid, meta = prewhiten_ar1(ret_df[col], is_mask)
        pw_df[f"pw_{col}"] = resid
        pw_meta[col] = meta

    pw_is = pw_df.iloc[1:split_idx].reset_index(drop=True)
    pw_oos = pw_df.iloc[split_idx:].reset_index(drop=True)

    # Quote-aligned CCF pairs (↑ = weaker local FX vs. USD for both USD/UZS and USD/AUD)
    ccf_pairs_raw = {
        "gold_to_usd_uzs": ("ret_gold", "ret_usd_uzs"),
        "gold_to_usdaud": ("ret_gold", "ret_usdaud"),
        "dxy_to_usd_uzs": ("ret_dxy", "ret_usd_uzs"),
        "brent_to_usd_uzs": ("ret_brent", "ret_usd_uzs"),
    }
    ccf_pairs_pw = {
        name: (f"pw_{x_col}", f"pw_{y_col}") for name, (x_col, y_col) in ccf_pairs_raw.items()
    }

    ccf_raw: dict[str, dict[str, Any]] = {}
    for name, (x_col, y_col) in ccf_pairs_raw.items():
        ccf_raw[name] = {
            "in_sample": compute_ccf(df_is, x_col, y_col, max_lag=MAX_CCF_LAG),
            "out_of_sample": compute_ccf(df_oos, x_col, y_col, max_lag=MAX_CCF_LAG),
        }

    ccf_pw: dict[str, dict[str, Any]] = {}
    for name, (x_col, y_col) in ccf_pairs_pw.items():
        ccf_pw[name] = {
            "in_sample": compute_ccf(pw_is, x_col, y_col, max_lag=MAX_CCF_LAG),
            "out_of_sample": compute_ccf(pw_oos, x_col, y_col, max_lag=MAX_CCF_LAG),
        }

    ccf_modes = {
        "prewhitened": ccf_pw,
        "raw": ccf_raw,
    }

    # Bidirectional Granger causality tests (quote-aligned USD/AUD benchmark)
    granger_pairs = {
        "Gold -> USD/UZS": ("ret_gold", "ret_usd_uzs"),
        "USD/UZS -> Gold": ("ret_usd_uzs", "ret_gold"),
        "DXY -> USD/UZS": ("ret_dxy", "ret_usd_uzs"),
        "USD/UZS -> DXY": ("ret_usd_uzs", "ret_dxy"),
        "Gold -> USD/AUD": ("ret_gold", "ret_usdaud"),
    }
    granger_results: dict[str, dict[str, Any]] = {}
    for label, (pred, targ) in granger_pairs.items():
        granger_results[label] = {
            "full": compute_granger(ret_df, pred, targ, max_lag=MAX_GRANGER_LAG),
            "in_sample": compute_granger(df_is, pred, targ, max_lag=MAX_GRANGER_LAG),
            "out_of_sample": compute_granger(df_oos, pred, targ, max_lag=MAX_GRANGER_LAG),
        }

    # 2-State Gaussian HMM regime model
    hmm_results = fit_hmm_regimes(ret_df, split_date=split_meta["split_date"], vol_window=VOL_WINDOW)

    # Rolling 60-day beta & correlation
    rolling_results = compute_rolling_metrics(ret_df, window=ROLLING_WINDOW)

    # Sterilization proxy hook
    sterilization = load_sterilization_proxy()

    # Morning Desk Note payload (default metrics reflect AR(1) pre-whitened CCF)
    latest_date = str(ret_df["date"].iloc[-1])
    latest_usd_uzs = _round_or_none(ret_df["usd_uzs"].iloc[-1], 2)
    current_regime_id = hmm_results["timeline"]["states"][-1]
    current_regime = hmm_results["timeline"]["regime_labels"][-1]
    latest_prob_high = hmm_results["timeline"]["prob_high_vol"][-1]
    prob_display = format_prob_pct(latest_prob_high)

    latest_gold_beta = _last_valid(rolling_results["gold_beta"])
    latest_gold_corr = _last_valid(rolling_results["gold_corr"])
    latest_dxy_beta = _last_valid(rolling_results["dxy_beta"])
    latest_dxy_corr = _last_valid(rolling_results["dxy_corr"])

    gu_pw_is = ccf_pw["gold_to_usd_uzs"]["in_sample"]
    gu_pw_oos = ccf_pw["gold_to_usd_uzs"]["out_of_sample"]
    ga_pw_oos = ccf_pw["gold_to_usdaud"]["out_of_sample"]
    last_run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    beta_str = f"{latest_gold_beta:+.4f}" if latest_gold_beta is not None else "n/a"
    desk_summary = (
        f"Fixing {latest_date}: USD/UZS {latest_usd_uzs:,.2f} | Regime: {current_regime} "
        f"(P(high-vol)={prob_display}) | 60d Gold beta {beta_str} | "
        f"AR(1) pre-whitened Gold→USD/UZS OOS: pos k={gu_pw_oos['max_pos_lag']} "
        f"(r={gu_pw_oos['max_pos_corr']:+.3f}, q={gu_pw_oos['max_pos_fdr_p']:.3f}) vs. "
        f"neg k={gu_pw_oos['max_neg_lag']} (r={gu_pw_oos['max_neg_corr']:+.3f}, "
        f"q={gu_pw_oos['max_neg_fdr_p']:.3f}) | Joint Q(1–20) p={gu_pw_oos['joint_q_p_value']:.3f} "
        f"[{gu_pw_oos['status']}]."
    )

    morning_desk_note = {
        "latest_date": latest_date,
        "latest_usd_uzs": latest_usd_uzs,
        "current_regime_id": current_regime_id,
        "current_regime": current_regime,
        "current_high_vol_prob": latest_prob_high,
        "current_high_vol_prob_display": prob_display,
        "latest_60d_gold_beta": latest_gold_beta,
        "latest_60d_gold_corr": latest_gold_corr,
        "latest_60d_dxy_beta": latest_dxy_beta,
        "latest_60d_dxy_corr": latest_dxy_corr,
        "peak_lag_is": gu_pw_is["peak_lag"],
        "peak_corr_is": gu_pw_is["peak_corr"],
        "peak_lag_oos": gu_pw_oos["peak_lag"],
        "peak_corr_oos": gu_pw_oos["peak_corr"],
        "oos_min_fdr_p": gu_pw_oos["min_fdr_p_value"],
        "oos_joint_q_p": gu_pw_oos["joint_q_p_value"],
        "oos_status": gu_pw_oos["status"],
        "benchmark_nonsync_warning": ga_pw_oos["nonsync_close_warning"]["detected"],
        "last_run_utc": last_run_utc,
        "desk_summary": desk_summary,
    }

    payload = _sanitize_json(
        {
            "quote_rule": "↑ = weaker local FX vs. USD",
            "split_metadata": split_meta,
            "prewhitening": {
                "method": "AR(1) OLS fitted strictly on In-Sample (Haugh 1976 residual CCF)",
                "series": pw_meta,
            },
            "adf": adf_summary,
            "ccf": ccf_pw,
            "ccf_modes": ccf_modes,
            "granger": granger_results,
            "hmm": hmm_results,
            "rolling": rolling_results,
            "sterilization": sterilization,
            "morning_desk_note": morning_desk_note,
        }
    )

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    LOGGER.info("Saved econometric analysis results to %s", output_path)
    return payload


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    results = run_analysis()
    note = results["morning_desk_note"]
    print("\n=== Morning Desk Note ===")
    print(note["desk_summary"])
    print("\nAR(1) Pre-Whitening (IS-fitted):")
    for col, meta in results["prewhitening"]["series"].items():
        print(f"  {col:<14} phi={meta['phi']:+.4f}  R2={meta['r2_is']:.4f}  resid_sd={meta['resid_std_is']:.6f}")
    print("\nCCF Comparison — Gold -> USD/UZS (OOS):")
    for mode in ("prewhitened", "raw"):
        b = results["ccf_modes"][mode]["gold_to_usd_uzs"]["out_of_sample"]
        print(
            f"  {mode:<12} | pos k={b['max_pos_lag']} (r={b['max_pos_corr']:+.3f}, q={b['max_pos_fdr_p']:.4f}) | "
            f"neg k={b['max_neg_lag']} (r={b['max_neg_corr']:+.3f}, q={b['max_neg_fdr_p']:.4f}) | "
            f"Q(1-20)={b['joint_q_stat']:.2f} (p={b['joint_q_p_value']:.4f}) | {b['status']}"
        )
    print("\nBenchmark — Gold -> USD/AUD (Pre-Whitened OOS):")
    ba = results["ccf_modes"]["prewhitened"]["gold_to_usdaud"]["out_of_sample"]
    print(
        f"  neg k={ba['max_neg_lag']} (r={ba['max_neg_corr']:+.3f}, q={ba['max_neg_fdr_p']:.4f}) | "
        f"nonsync={ba['nonsync_close_warning']['detected']} | {ba['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
