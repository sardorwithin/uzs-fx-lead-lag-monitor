"""Calendar alignment (DuckDB SQL), log returns, and ADF stationarity checks.

Missing-value & look-ahead convention:
- Global holiday gaps are forward-filled up to FFILL_LIMIT=3 consecutive trading days.
- Each CBU fixing date t (Tashkent, UTC+5) pairs strictly with the most recent
  available global close with global_source_date < t (conservative lag-1 alignment).
- Rows where usd_uzs or core global series remain missing after ffill(limit=3) are dropped.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.config import (
    ADF_SUMMARY_PATH,
    ALIGNED_MACRO_PATH,
    CBU_CURRENCIES,
    CBU_RAW_PATH,
    FFILL_LIMIT,
    GLOBAL_RAW_PATH,
    GLOBAL_TICKERS,
    OUTLIER_Z_THRESH,
    PROCESSED_DIR,
)
from src.data_quality import (
    check_no_lookahead_bias,
    flag_outliers,
    validate_cbu_schema,
    validate_global_schema,
)

LOGGER = logging.getLogger(__name__)

CBU_LEVEL_COLS = [f"{c.lower()}_uzs" for c in CBU_CURRENCIES]
GLOBAL_LEVEL_COLS = list(GLOBAL_TICKERS.keys())
ALL_LEVEL_COLS = CBU_LEVEL_COLS + GLOBAL_LEVEL_COLS


def _run_adf(series: pd.Series) -> dict:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 20:
        return {
            "statistic": None,
            "p_value": None,
            "n_obs": int(len(clean)),
            "stationary_5pct": None,
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        res = adfuller(clean.to_numpy(dtype=float), autolag="AIC")
    stat = float(res[0])
    pval = float(res[1])
    return {
        "statistic": round(stat, 4),
        "p_value": round(pval, 6),
        "n_obs": int(res[3]),
        "stationary_5pct": bool(pval < 0.05),
    }


def align_datasets(
    cbu_df: pd.DataFrame,
    global_df: pd.DataFrame,
    ffill_limit: int = FFILL_LIMIT,
) -> pd.DataFrame:
    """Pivot CBU rates via DuckDB SQL and align with strictly lagged global closes."""
    validate_cbu_schema(cbu_df)
    validate_global_schema(global_df)

    cbu_work = cbu_df.copy()
    cbu_work["date"] = cbu_work["date"].astype(str)
    global_work = global_df.copy()
    global_work["date"] = global_work["date"].astype(str)

    con = duckdb.connect(database=":memory:")
    try:
        con.register("cbu_raw", cbu_work)
        con.register("global_raw", global_work)

        pivot_exprs = ",\n            ".join(
            f"MAX(CASE WHEN currency = '{ccy}' THEN rate_per_unit END) AS {ccy.lower()}_uzs"
            for ccy in CBU_CURRENCIES
        )
        cbu_pivot = con.execute(
            f"""
            SELECT
                date,
                {pivot_exprs}
            FROM cbu_raw
            GROUP BY date
            ORDER BY date
            """
        ).df()

        # Unified calendar spine of all observed CBU + global trading dates
        global_spine = con.execute(
            """
            WITH spine AS (
                SELECT DISTINCT date FROM cbu_raw
                UNION
                SELECT DISTINCT date FROM global_raw
            )
            SELECT
                s.date,
                g.gold,
                g.dxy,
                g.brent,
                g.audusd,
                CASE
                    WHEN g.gold IS NOT NULL
                      OR g.dxy IS NOT NULL
                      OR g.brent IS NOT NULL
                      OR g.audusd IS NOT NULL
                    THEN g.date
                    ELSE NULL
                END AS global_source_date
            FROM spine s
            LEFT JOIN global_raw g ON s.date = g.date
            ORDER BY s.date
            """
        ).df()
    finally:
        con.close()

    # Forward-fill global holiday gaps up to limit=3 consecutive trading days
    for col in GLOBAL_LEVEL_COLS:
        global_spine[col] = pd.to_numeric(global_spine[col], errors="coerce").ffill(
            limit=ffill_limit
        )
    global_spine["global_source_date"] = global_spine["global_source_date"].ffill(
        limit=ffill_limit
    )

    # Shift global block by 1 trading day so row date t strictly holds info from < t
    global_lagged = global_spine.copy()
    shift_cols = GLOBAL_LEVEL_COLS + ["global_source_date"]
    global_lagged[shift_cols] = global_lagged[shift_cols].shift(1)

    # Join CBU pivot to strictly lagged global closes via DuckDB SQL
    con2 = duckdb.connect(database=":memory:")
    try:
        con2.register("cbu_pivot", cbu_pivot)
        con2.register("global_lagged", global_lagged)
        aligned = con2.execute(
            """
            SELECT
                c.date,
                g.global_source_date,
                c.usd_uzs,
                c.eur_uzs,
                c.rub_uzs,
                c.cny_uzs,
                c.aud_uzs,
                g.gold,
                g.dxy,
                g.brent,
                g.audusd
            FROM cbu_pivot c
            LEFT JOIN global_lagged g ON c.date = g.date
            ORDER BY c.date
            """
        ).df()
    finally:
        con2.close()

    # Drop rows missing usd_uzs or core global series after ffill(limit=3)
    before_drop = len(aligned)
    aligned = aligned.dropna(subset=["usd_uzs"] + GLOBAL_LEVEL_COLS + ["global_source_date"])
    aligned = (
        aligned.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    LOGGER.info(
        "Aligned %d rows (dropped %d rows missing usd_uzs or global series beyond ffill limit=%d).",
        len(aligned),
        before_drop - len(aligned),
        ffill_limit,
    )

    # Compute stationary log returns: r_t = ln(P_t / P_{t-1})
    for col in ALL_LEVEL_COLS:
        prices = pd.to_numeric(aligned[col], errors="coerce")
        aligned[f"ret_{col}"] = np.log(prices / prices.shift(1))

    # Align free-floating benchmark quote direction with USD/UZS (↑ = weaker local FX vs. USD)
    aligned["usdaud"] = 1.0 / pd.to_numeric(aligned["audusd"], errors="coerce")
    aligned["ret_usdaud"] = np.log(aligned["usdaud"] / aligned["usdaud"].shift(1))

    # Guard checks: outlier logging (non-destructive) and strict no-look-ahead assertion
    for col in ALL_LEVEL_COLS + ["usdaud"]:
        flag_outliers(aligned[f"ret_{col}"], z_thresh=OUTLIER_Z_THRESH, name=f"ret_{col}")

    check_no_lookahead_bias(aligned)
    return aligned


def compute_adf_summary(aligned_df: pd.DataFrame) -> dict[str, dict]:
    """Run Augmented Dickey-Fuller tests on both raw levels and log returns."""
    summary: dict[str, dict] = {}
    for col in ALL_LEVEL_COLS + ["usdaud"]:
        summary[col] = {
            "level": _run_adf(aligned_df[col]),
            "log_return": _run_adf(aligned_df[f"ret_{col}"]),
        }
    return summary


def run_clean_align(
    cbu_path: Path = CBU_RAW_PATH,
    global_path: Path = GLOBAL_RAW_PATH,
    aligned_path: Path = ALIGNED_MACRO_PATH,
    adf_path: Path = ADF_SUMMARY_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Execute full load -> validate -> align -> ADF pipeline."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cbu_df = pd.read_parquet(cbu_path)
    global_df = pd.read_parquet(global_path)

    aligned = align_datasets(cbu_df, global_df)
    adf_summary = compute_adf_summary(aligned)

    aligned.to_parquet(aligned_path, index=False)
    with open(adf_path, "w", encoding="utf-8") as fh:
        json.dump(adf_summary, fh, indent=2)

    LOGGER.info("Saved aligned dataset (%d rows) to %s", len(aligned), aligned_path)
    LOGGER.info("Saved ADF summary to %s", adf_path)
    return aligned, adf_summary


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    aligned, adf = run_clean_align()

    print(
        f"\nAligned macro dataset: {len(aligned)} rows "
        f"({aligned['date'].min()} -> {aligned['date'].max()}), "
        f"duplicates={int(aligned['date'].duplicated().sum())}"
    )
    print("\nADF Stationarity Summary (Augmented Dickey-Fuller):")
    print(f"{'Series':<12} {'Level Stat':>11} {'Level p':>10} {'Ret Stat':>11} {'Ret p':>10} {'Ret Stat?':>10}")
    print("-" * 70)
    for col, res in adf.items():
        lv = res["level"]
        rt = res["log_return"]
        print(
            f"{col:<12} {lv['statistic']:>11.4f} {lv['p_value']:>10.4f} "
            f"{rt['statistic']:>11.4f} {rt['p_value']:>10.6f} {str(rt['stationary_5pct']):>10}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
