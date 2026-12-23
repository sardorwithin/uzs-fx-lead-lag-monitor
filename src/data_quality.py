"""Schema, integrity, outlier, and look-ahead bias guards for FX macro data."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import GLOBAL_TICKERS, OUTLIER_Z_THRESH

LOGGER = logging.getLogger(__name__)

CBU_REQUIRED_COLUMNS = {
    "date",
    "currency",
    "rate_uzs",
    "nominal",
    "diff",
    "fetched_at_utc",
    "rate_per_unit",
}

GLOBAL_REQUIRED_COLUMNS = {"date"} | set(GLOBAL_TICKERS.keys())


def validate_cbu_schema(df: pd.DataFrame) -> None:
    """Validate CBU raw exchange-rate DataFrame; raise ValueError on failure."""
    if df is None or df.empty:
        raise ValueError("CBU DataFrame is empty.")

    missing = CBU_REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CBU DataFrame missing required columns: {sorted(missing)}")

    key_nulls = df[["date", "currency", "rate_per_unit"]].isna().sum()
    if (key_nulls > 0).any():
        raise ValueError(f"CBU DataFrame contains nulls in key columns: {key_nulls.to_dict()}")

    non_positive = int((df["rate_per_unit"] <= 0).sum())
    if non_positive > 0:
        raise ValueError(f"CBU DataFrame has {non_positive} rows with rate_per_unit <= 0.")

    dups = int(df.duplicated(subset=["date", "currency"]).sum())
    if dups > 0:
        raise ValueError(f"CBU DataFrame has {dups} duplicate (date, currency) rows.")


def validate_global_schema(df: pd.DataFrame) -> None:
    """Validate global macro DataFrame; raise ValueError on failure."""
    if df is None or df.empty:
        raise ValueError("Global macro DataFrame is empty.")

    missing = GLOBAL_REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Global macro DataFrame missing required columns: {sorted(missing)}")

    if df["date"].isna().any():
        raise ValueError("Global macro DataFrame contains null dates.")

    dups = int(df.duplicated(subset=["date"]).sum())
    if dups > 0:
        raise ValueError(f"Global macro DataFrame has {dups} duplicate date rows.")

    price_cols = list(GLOBAL_TICKERS.keys())
    for col in price_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            raise ValueError(f"Global macro column '{col}' is completely null.")
        non_positive = int((non_null <= 0).sum())
        if non_positive > 0:
            raise ValueError(
                f"Global macro column '{col}' has {non_positive} non-positive prices."
            )


def check_no_lookahead_bias(aligned_df: pd.DataFrame) -> None:
    """Assert global close dates strictly precede CBU Tashkent (UTC+5) fixing dates.

    CBU publishes official rates in Tashkent (UTC+5) before US futures/FX closes
    on calendar date t are finalized. To avoid look-ahead leakage, every row aligned
    to CBU date t must pair with global_source_date < t.
    """
    required = {"date", "global_source_date"}
    missing = required - set(aligned_df.columns)
    if missing:
        raise ValueError(f"Aligned DataFrame missing columns for look-ahead check: {sorted(missing)}")

    if aligned_df.empty:
        raise ValueError("Aligned DataFrame is empty.")

    cbu_dates = pd.to_datetime(aligned_df["date"])
    global_dates = pd.to_datetime(aligned_df["global_source_date"])

    if global_dates.isna().any():
        n_null = int(global_dates.isna().sum())
        raise ValueError(f"Found {n_null} rows with missing global_source_date.")

    violations = global_dates >= cbu_dates
    n_viol = int(violations.sum())
    if n_viol > 0:
        sample = aligned_df.loc[violations, ["date", "global_source_date"]].head(5).to_dict(
            orient="records"
        )
        raise ValueError(
            f"Look-ahead bias detected in {n_viol} rows where global_source_date >= date. "
            f"Sample: {sample}"
        )


def flag_outliers(
    series: pd.Series,
    z_thresh: float = OUTLIER_Z_THRESH,
    name: str | None = None,
) -> pd.Series:
    """Log extreme single-day moves (|z| > z_thresh) without dropping observations.

    Returns a boolean mask aligned with `series.index`.
    """
    label = name or str(series.name or "series")
    mask = pd.Series(False, index=series.index, dtype=bool)
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 3:
        return mask

    std = float(clean.std(ddof=1))
    if not np.isfinite(std) or std == 0.0:
        return mask

    mean = float(clean.mean())
    z_scores = (clean - mean) / std
    flagged = z_scores.abs() > z_thresh
    if flagged.any():
        idx_list = clean.index[flagged].tolist()
        max_z = float(z_scores.abs().max())
        LOGGER.warning(
            "Outlier guard flagged %d observation(s) in '%s' (|z| > %.1f, max |z|=%.2f) at indices: %s",
            int(flagged.sum()),
            label,
            z_thresh,
            max_z,
            idx_list[:10],
        )
        mask.loc[idx_list] = True
    return mask


def summarize_columns(df: pd.DataFrame, columns: Iterable[str]) -> dict[str, int]:
    """Return null counts for selected columns."""
    return {col: int(df[col].isna().sum()) for col in columns if col in df.columns}
