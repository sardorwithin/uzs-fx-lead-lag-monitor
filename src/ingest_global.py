"""Ingest global macro benchmark daily closes from Yahoo Finance via yfinance.

Tickers (from src.config.GLOBAL_TICKERS):
- gold:   GC=F
- dxy:    DX-Y.NYB
- brent:  BZ=F
- audusd: AUDUSD=X

Normalizes MultiIndex columns across yfinance versions, converts timestamps to
UTC YYYY-MM-DD strings with timezone stripped, deduplicates by date, and stores
data/raw/global_macro.parquet.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import (
    DEFAULT_LOOKBACK_DAYS,
    GLOBAL_RAW_PATH,
    GLOBAL_TICKERS,
    RAW_DIR,
)

LOGGER = logging.getLogger(__name__)


def _extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract a 1D Close series from either flat or MultiIndex yfinance output."""
    if df.empty:
        return pd.Series(dtype="float64", name=ticker)

    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = [str(c) for c in df.columns.get_level_values(0)]
        lvl1 = [str(c) for c in df.columns.get_level_values(1)]
        if "Close" in lvl0 and ticker in lvl1:
            s = df.xs("Close", axis=1, level=0)[ticker]
        elif "Close" in lvl1 and ticker in lvl0:
            s = df[ticker]["Close"]
        elif ticker in lvl0:
            sub = df[ticker]
            s = sub["Close"] if "Close" in sub.columns else sub.iloc[:, 0]
        elif "Close" in lvl0:
            sub = df.xs("Close", axis=1, level=0)
            s = sub[ticker] if ticker in sub.columns else sub.iloc[:, 0]
        else:
            raise KeyError(f"Could not find Close column for {ticker} in {df.columns.tolist()}")
    else:
        if "Close" in df.columns:
            s = df["Close"]
        elif ticker in df.columns:
            s = df[ticker]
        else:
            raise KeyError(f"Could not find Close column for {ticker} in {df.columns.tolist()}")

    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").rename(ticker)


def _normalize_date_index(idx: pd.Index) -> pd.Index:
    """Convert index to UTC date strings (YYYY-MM-DD) without timezone info."""
    dt_idx = pd.to_datetime(idx)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
    return dt_idx.normalize().strftime("%Y-%m-%d")


def _download_global(start_date: str, end_date: str) -> pd.DataFrame:
    """Download daily Close prices for all configured global tickers."""
    tickers = list(GLOBAL_TICKERS.values())
    ticker_to_name = {v: k for k, v in GLOBAL_TICKERS.items()}

    LOGGER.info("Downloading yfinance data for %s (%s -> %s)", tickers, start_date, end_date)
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    series_map: dict[str, pd.Series] = {}
    for canonical, ticker in GLOBAL_TICKERS.items():
        s: pd.Series | None = None
        if raw is not None and not raw.empty:
            try:
                cand = _extract_close_series(raw, ticker)
                if cand.notna().any():
                    s = cand
            except (KeyError, ValueError, TypeError) as exc:
                LOGGER.warning("Batch extract failed for %s (%s): %s", canonical, ticker, exc)

        if s is None or not s.notna().any():
            LOGGER.info("Falling back to individual yfinance download for %s (%s)", canonical, ticker)
            single = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            if single is not None and not single.empty:
                s = _extract_close_series(single, ticker)

        if s is None or not s.notna().any():
            raise RuntimeError(f"No valid yfinance data returned for {canonical} ({ticker}).")

        s = s.copy()
        s.index = _normalize_date_index(s.index)
        s = s[~s.index.duplicated(keep="last")]
        series_map[canonical] = s.rename(canonical)

    out = pd.DataFrame(series_map)
    out.index.name = "date"
    out = out.reset_index()
    out["date"] = out["date"].astype(str)
    for col in GLOBAL_TICKERS.keys():
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=list(GLOBAL_TICKERS.keys()), how="all")
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    # Verify expected columns
    expected = ["date"] + list(GLOBAL_TICKERS.keys())
    _ = ticker_to_name  # explicit mapping kept for clarity
    return out[expected]


def run_smoke_test() -> int:
    """Fetch last 14 calendar days without overwriting production parquet."""
    today = date.today()
    start = (today - timedelta(days=14)).isoformat()
    end = (today + timedelta(days=1)).isoformat()
    df = _download_global(start_date=start, end_date=end)
    if df.empty:
        LOGGER.error("Global macro smoke test returned no rows.")
        return 1
    print("Global Macro Smoke Test (last 14 calendar days):")
    print(df.tail(10).to_string(index=False))
    return 0


def ingest_global(
    days: int = DEFAULT_LOOKBACK_DAYS + 14,
    output_path: Path = GLOBAL_RAW_PATH,
) -> pd.DataFrame:
    """Backfill or incrementally update global_macro.parquet."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    end_str = (today + timedelta(days=1)).isoformat()

    existing_df = pd.DataFrame()
    if output_path.exists():
        existing_df = pd.read_parquet(output_path)
        if not existing_df.empty:
            max_existing = date.fromisoformat(str(existing_df["date"].max()))
            # 5-day overlap handles revised/delayed settlement closes cleanly
            start_date = max_existing - timedelta(days=5)
            LOGGER.info(
                "Existing global parquet found (%d rows, max date %s). Incremental fetch from %s.",
                len(existing_df),
                max_existing.isoformat(),
                start_date.isoformat(),
            )
        else:
            start_date = today - timedelta(days=days)
    else:
        start_date = today - timedelta(days=days)
        LOGGER.info(
            "No existing global parquet found. Backfilling from %s to %s.",
            start_date.isoformat(),
            end_str,
        )

    fresh = _download_global(start_date=start_date.isoformat(), end_date=end_str)

    if not existing_df.empty:
        combined = pd.concat([existing_df, fresh], ignore_index=True)
    else:
        combined = fresh

    # Keep the latest non-null values when deduplicating overlapping dates
    combined["date"] = combined["date"].astype(str)
    combined = (
        combined.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    expected = ["date"] + list(GLOBAL_TICKERS.keys())
    combined = combined[expected]
    combined.to_parquet(output_path, index=False)
    LOGGER.info(
        "Saved %d global macro rows (%s to %s) to %s",
        len(combined),
        combined["date"].min(),
        combined["date"].max(),
        output_path,
    )
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest global macro benchmarks via yfinance.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fetch last 14 days and print a summary table without saving.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS + 14,
        help="Historical backfill window in calendar days when no parquet exists.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    if args.smoke_test:
        return run_smoke_test()
    df = ingest_global(days=args.days)
    print(f"Global ingest complete: {len(df)} rows ({df['date'].min()} -> {df['date'].max()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
