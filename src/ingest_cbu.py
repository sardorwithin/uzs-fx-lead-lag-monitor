"""Ingest official exchange rates from the Central Bank of Uzbekistan (CBU) API.

Live endpoint schema verified against https://cbu.uz/en/arkhiv-kursov-valyut/json/:
- Latest all currencies:   GET {CBU_BASE_URL}/
- All currencies by date:  GET {CBU_BASE_URL}/all/{YYYY-MM-DD}/
- Single currency by date: GET {CBU_BASE_URL}/{CODE}/{YYYY-MM-DD}/

Response Date values use DD.MM.YYYY and are normalized to ISO YYYY-MM-DD.
Weekend/holiday queries return the prior business day's fixing date; we therefore
request weekdays only and deduplicate on (date, currency).
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from src.config import (
    CBU_BASE_URL,
    CBU_CURRENCIES,
    CBU_RAW_PATH,
    DEFAULT_LOOKBACK_DAYS,
    MAX_RETRIES,
    RAW_DIR,
    REQUEST_TIMEOUT_SEC,
)

LOGGER = logging.getLogger(__name__)
USER_AGENT = "uzs-fx-lead-lag-monitor/1.0 (+https://github.com)"
POLITE_DELAY_SEC = 0.05
_THREAD_LOCAL = threading.local()


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def _get_thread_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = _create_session()
        _THREAD_LOCAL.session = session
    return session


def _request_json(
    url: str,
    session: requests.Session | None = None,
    timeout: int = REQUEST_TIMEOUT_SEC,
    max_retries: int = MAX_RETRIES,
) -> list[dict]:
    """Perform GET with exponential backoff on transient errors."""
    sess = session or _create_session()
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"Transient HTTP {resp.status_code} for {url}", response=resp
                )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list):
                raise ValueError(f"Unexpected CBU payload type {type(payload)} for {url}")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                backoff = 0.5 * (2 ** (attempt - 1))
                LOGGER.warning(
                    "CBU request failed (attempt %d/%d) for %s: %s; retrying in %.1fs",
                    attempt,
                    max_retries,
                    url,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def _parse_records(
    payload: list[dict],
    allowed_currencies: set[str] | None,
    fetched_at_utc: str,
) -> list[dict]:
    rows: list[dict] = []
    for item in payload:
        ccy = str(item.get("Ccy", "")).strip().upper()
        if not ccy:
            continue
        if allowed_currencies is not None and ccy not in allowed_currencies:
            continue
        raw_date = str(item.get("Date", "")).strip()
        if not raw_date:
            continue
        iso_date = datetime.strptime(raw_date, "%d.%m.%Y").strftime("%Y-%m-%d")
        nominal = int(str(item.get("Nominal", "1")).strip())
        rate_uzs = float(str(item.get("Rate", "nan")).strip())
        diff_raw = str(item.get("Diff", "0")).strip()
        diff = float(diff_raw) if diff_raw not in ("", "None") else 0.0
        rows.append(
            {
                "date": iso_date,
                "currency": ccy,
                "rate_uzs": rate_uzs,
                "nominal": nominal,
                "diff": diff,
                "fetched_at_utc": fetched_at_utc,
                "rate_per_unit": rate_uzs / nominal if nominal > 0 else float("nan"),
            }
        )
    return rows


def fetch_cbu_date(
    date_str: str,
    currency: str | None = None,
    session: requests.Session | None = None,
) -> list[dict]:
    """Fetch CBU rates for a single YYYY-MM-DD date.

    If currency is given, queries /{CODE}/{YYYY-MM-DD}/.
    Otherwise queries /all/{YYYY-MM-DD}/ and filters to CBU_CURRENCIES.
    """
    if currency:
        code = currency.strip().upper()
        url = f"{CBU_BASE_URL}/{code}/{date_str}/"
        allowed: set[str] | None = {code}
    else:
        url = f"{CBU_BASE_URL}/all/{date_str}/"
        allowed = set(CBU_CURRENCIES)

    fetched_at = datetime.now(timezone.utc).isoformat()
    payload = _request_json(url, session=session)
    if POLITE_DELAY_SEC > 0:
        time.sleep(POLITE_DELAY_SEC)
    return _parse_records(payload, allowed, fetched_at)


def fetch_cbu_latest(session: requests.Session | None = None) -> list[dict]:
    """Fetch the latest published rates across configured currencies."""
    url = f"{CBU_BASE_URL}/"
    fetched_at = datetime.now(timezone.utc).isoformat()
    payload = _request_json(url, session=session)
    return _parse_records(payload, set(CBU_CURRENCIES), fetched_at)


def _iter_weekdays(start: date, end: date) -> list[str]:
    days: list[str] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:  # Mon..Fri
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def _to_dataframe(rows: Iterable[dict]) -> pd.DataFrame:
    cols = [
        "date",
        "currency",
        "rate_uzs",
        "nominal",
        "diff",
        "fetched_at_utc",
        "rate_per_unit",
    ]
    df = pd.DataFrame(list(rows), columns=cols)
    if df.empty:
        return df
    df["date"] = df["date"].astype(str)
    df["currency"] = df["currency"].astype(str).str.upper()
    df["rate_uzs"] = pd.to_numeric(df["rate_uzs"], errors="coerce")
    df["nominal"] = pd.to_numeric(df["nominal"], errors="coerce").astype("int64")
    df["diff"] = pd.to_numeric(df["diff"], errors="coerce")
    df["rate_per_unit"] = df["rate_uzs"] / df["nominal"]
    df = (
        df.sort_values(["date", "currency", "fetched_at_utc"])
        .drop_duplicates(subset=["date", "currency"], keep="last")
        .reset_index(drop=True)
    )
    return df


def run_smoke_test() -> int:
    """Fetch last 7 calendar days of USD without overwriting production data."""
    today = date.today()
    start = today - timedelta(days=6)
    session = _create_session()
    rows: list[dict] = []
    cur = start
    while cur <= today:
        rows.extend(fetch_cbu_date(cur.isoformat(), currency="USD", session=session))
        cur += timedelta(days=1)
    df = _to_dataframe(rows)
    if df.empty:
        LOGGER.error("CBU smoke test returned no rows.")
        return 1
    print("CBU Smoke Test (USD, last 7 calendar days, deduplicated by fixing date):")
    print(df[["date", "currency", "rate_uzs", "nominal", "diff", "rate_per_unit"]].to_string(index=False))
    return 0


def ingest_cbu(
    days: int = DEFAULT_LOOKBACK_DAYS,
    workers: int = 6,
    output_path: Path = CBU_RAW_PATH,
) -> pd.DataFrame:
    """Backfill or incrementally update CBU FX parquet store."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()

    existing_df = pd.DataFrame()
    if output_path.exists():
        existing_df = pd.read_parquet(output_path)
        if not existing_df.empty:
            max_existing = date.fromisoformat(str(existing_df["date"].max()))
            start_date = max_existing + timedelta(days=1)
            LOGGER.info(
                "Existing CBU parquet found (%d rows, max date %s). Incremental fetch from %s.",
                len(existing_df),
                max_existing.isoformat(),
                start_date.isoformat(),
            )
        else:
            start_date = today - timedelta(days=days)
    else:
        start_date = today - timedelta(days=days)
        LOGGER.info(
            "No existing CBU parquet found. Backfilling from %s to %s (~%d weekdays).",
            start_date.isoformat(),
            today.isoformat(),
            len(_iter_weekdays(start_date, today)),
        )

    dates_to_fetch = _iter_weekdays(start_date, today) if start_date <= today else []
    new_rows: list[dict] = []

    if dates_to_fetch:
        LOGGER.info(
            "Fetching %d weekday snapshots from CBU with %d worker(s)...",
            len(dates_to_fetch),
            workers,
        )
        failed_dates: list[str] = []

        def _worker(d_str: str) -> list[dict]:
            return fetch_cbu_date(d_str, currency=None, session=_get_thread_session())

        if workers <= 1 or len(dates_to_fetch) <= 5:
            session = _create_session()
            for d_str in dates_to_fetch:
                try:
                    new_rows.extend(fetch_cbu_date(d_str, currency=None, session=session))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.error("Failed CBU date %s: %s", d_str, exc)
                    failed_dates.append(d_str)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {pool.submit(_worker, d): d for d in dates_to_fetch}
                completed = 0
                for fut in as_completed(future_map):
                    d_str = future_map[fut]
                    completed += 1
                    try:
                        new_rows.extend(fut.result())
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.error("Failed CBU date %s: %s", d_str, exc)
                        failed_dates.append(d_str)
                    if completed % 50 == 0 or completed == len(dates_to_fetch):
                        LOGGER.info("CBU progress: %d/%d weekdays fetched", completed, len(dates_to_fetch))

        if failed_dates:
            LOGGER.warning("Skipped %d failed CBU dates: %s", len(failed_dates), failed_dates[:10])

    # Always pull latest endpoint to ensure the most recent fixing is captured
    try:
        new_rows.extend(fetch_cbu_latest(session=_create_session()))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not fetch CBU latest endpoint: %s", exc)

    frames = []
    if not existing_df.empty:
        frames.append(existing_df)
    if new_rows:
        frames.append(_to_dataframe(new_rows))

    if not frames:
        raise RuntimeError("No CBU data available from cache or network.")

    combined = _to_dataframe(pd.concat(frames, ignore_index=True).to_dict(orient="records"))
    combined.to_parquet(output_path, index=False)
    LOGGER.info(
        "Saved %d CBU rows (%s to %s) across %s to %s",
        len(combined),
        combined["date"].min(),
        combined["date"].max(),
        sorted(combined["currency"].unique().tolist()),
        output_path,
    )
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest CBU FX exchange rates.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fetch last 7 days of USD only and print a summary table.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Historical backfill window in calendar days when no parquet exists.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of worker threads for historical backfill.",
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
    df = ingest_cbu(days=args.days, workers=args.workers)
    print(f"CBU ingest complete: {len(df)} rows ({df['date'].min()} -> {df['date'].max()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
