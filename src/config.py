"""Centralized configuration for the UZS FX & Commodities Lead-Lag Monitor."""

from pathlib import Path

# Directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"

# File paths
CBU_RAW_PATH = RAW_DIR / "cbu_fx.parquet"
GLOBAL_RAW_PATH = RAW_DIR / "global_macro.parquet"
STERILIZATION_CSV_PATH = RAW_DIR / "cbu_sterilization.csv"
ALIGNED_MACRO_PATH = PROCESSED_DIR / "aligned_macro.parquet"
ADF_SUMMARY_PATH = PROCESSED_DIR / "adf_summary.json"
ANALYSIS_RESULTS_PATH = PROCESSED_DIR / "analysis_results.json"
DASHBOARD_HTML_PATH = DOCS_DIR / "index.html"

# CBU API configuration
CBU_BASE_URL = "https://cbu.uz/en/arkhiv-kursov-valyut/json"
CBU_CURRENCIES = ["USD", "EUR", "RUB", "CNY", "AUD"]

# Global macro tickers (yfinance)
GLOBAL_TICKERS = {
    "gold": "GC=F",
    "dxy": "DX-Y.NYB",
    "brent": "BZ=F",
    "audusd": "AUDUSD=X",
}

# Historical window & econometric parameters
DEFAULT_LOOKBACK_DAYS = 730
IN_SAMPLE_RATIO = 0.70
MAX_CCF_LAG = 20
MAX_GRANGER_LAG = 10
ROLLING_WINDOW = 60
VOL_WINDOW = 20
FFILL_LIMIT = 3
OUTLIER_Z_THRESH = 6.0

# Networking parameters
REQUEST_TIMEOUT_SEC = 15
MAX_RETRIES = 3
