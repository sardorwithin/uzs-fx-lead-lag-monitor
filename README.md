# UZS FX & Commodities Lead-Lag Monitor

Daily automated pipeline and static dashboard testing whether global gold prices (`GC=F`), the US dollar index (`DX-Y.NYB`), and Brent crude (`BZ=F`) lead the Uzbek som (`USD/UZS`). The pipeline ingests fresh rates every morning, runs stationarity and lead-lag tests, classifies volatility states with a 2-state Gaussian Hidden Markov Model (HMM), and publishes `docs/index.html` to GitHub Pages.

**Live dashboard:** https://sardorwithin.github.io/uzs-fx-lead-lag-monitor/

## Background: CBU Principle of Neutrality

Uzbekistan is a major gold producer. The Central Bank of Uzbekistan (CBU) operates under a sterilization framework called the **Principle of Neutrality**:

1. The CBU buys refined gold from domestic producers (Navoi, Almalyk) and pays in newly created UZS.
2. To absorb that added liquidity, the CBU sells roughly the same dollar value of USD reserves into the domestic FX market.
3. Settlements, reserve buffers, and FX auctions operate on days-to-weeks cycles. The hypothesis is that global gold shocks could appear in `USD/UZS` later than in free-floating commodity currencies such as the Australian dollar.

## Current Findings

Raw return correlations occasionally suggest a multi-day or roughly two-week lag from gold to `USD/UZS`. Once each series is pre-whitened with an AR(1) filter, evaluated out of sample, and adjusted across 21 lags (`k=0..20`) using Benjamini-Hochberg false discovery rate (FDR) control, that signal does not hold up (`min q = 0.205` in the pre-whitened out-of-sample window; classified as noisy / insignificant).

On the free-floating `USD/AUD` benchmark, the sharp `k=1` spike against gold is a non-synchronous close artifact caused by cutoff differences between COMEX gold futures (`GC=F`) and daily FX fixing timestamps.

## Methodology & Data Guards

* **Strict lag-1 alignment (no look-ahead bias):** CBU daily fixings in Tashkent (`UTC+5`) are published before US futures and FX closes finalize. Every CBU date is paired strictly with the latest global close from a prior calendar date (`global_source_date < cbu_date`).
* **Holiday gap handling:** Global market holidays are forward-filled for up to 3 consecutive trading days (`ffill(limit=3)`). Rows missing `usd_uzs` or global series beyond that limit are dropped.
* **Stationary inputs:** Cross-correlation, Granger causality, rolling 60-day beta/correlation, and HMM features operate on log returns, not raw price levels. Augmented Dickey-Fuller (ADF) tests are saved in `data/processed/adf_summary.json`.
* **Quote direction alignment:** The benchmark is inverted to `USD/AUD` (`1 / AUDUSD`) so both `USD/UZS` and `USD/AUD` share the same sign convention: higher values mean a weaker local currency against USD.
* **Chronological 70/30 split:** The AR(1) pre-whitening filters and the 2-state HMM are fitted strictly on the first 70% of observations (in-sample) and evaluated on the most recent 30% (out-of-sample).
* **Multiple-testing control:** Two-sided Student-t p-values across all 21 CCF lags (`k=0..20`) are adjusted with Benjamini-Hochberg FDR alongside a joint Haugh-Box / Ljung-Box `Q(1-20)` portmanteau test. Granger causality lags are also BH-FDR adjusted across tested lags.
* **Regime detection:** A 2-state Gaussian HMM uses standardized 20-day rolling realized volatility and mean absolute return of `USD/UZS`, ordering State 0 as lower-volatility (`Managed / Low-Vol`, ~4% annualized vol) and State 1 as higher-volatility (`Shock-Absorbing / High-Vol`, ~7%+ annualized vol). Extreme posterior probabilities are formatted as `<0.1%` or `>99.9%` rather than `0.0%` or `100.0%`.

## Running Locally & Automation

Requires Python 3.12+.

```powershell
# Install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the full pipeline
.\.venv\Scripts\python.exe -m src.ingest_cbu
.\.venv\Scripts\python.exe -m src.ingest_global
.\.venv\Scripts\python.exe -m src.clean_align
.\.venv\Scripts\python.exe -m src.analysis
.\.venv\Scripts\python.exe -m src.build_dashboard

# Verify schema, math, alignment, and dashboard checks
.\.venv\Scripts\pytest.exe -v
```

**Daily automation:** `.github/workflows/daily_pipeline.yml` runs on a `06:00 UTC` daily cron schedule (and supports manual `workflow_dispatch`). It executes the pipeline scripts, runs `pytest -v`, and commits updated `data/` files and `docs/index.html` using `permissions: contents: write`.

**Optional sterilization ratio hook:** `src/analysis.py` computes `USD Sold / (Gold Purchased in UZS / Avg USD/UZS)` when `data/raw/cbu_sterilization.csv` is present (columns: `period, usd_sold_mn, gold_purchased_uzs_bn, avg_usd_uzs_rate`).

## Limitations & Assumptions

* **Linear, univariate pre-whitening:** The AR(1) filter removes first-order autocorrelation in each series independently. It assumes linear dynamics and will miss higher-order serial dependence, structural breaks, or nonlinear intervention thresholds.
* **Non-synchronous closing timestamps:** Global futures (`GC=F`, `BZ=F`, `DX-Y.NYB`) and FX markets close at different times than Tashkent CBU fixings (`UTC+5`). Even with the 1-day lag guard, the `k=1` spike on `USD/AUD` shows how timestamp offsets can mimic a 1-day lead-lag effect.
* **Official fixing vs. market-clearing rate:** The pipeline uses the CBU official daily fixing, which reflects a managed FX schedule rather than continuous intraday order flow. It does not capture bid-ask spreads, bank-level quotes, or intraday liquidity stress.
* **Small out-of-sample window:** With roughly 149 trading days (~7 months) in the 30% OOS split, the pointwise 95% confidence band is wide (`±0.161`). Weak-to-moderate effects may fail to clear significance thresholds due to low sample power.
* **Forward-filling holiday gaps:** Filling missing global dates for up to 3 trading days implies zero return on filled days, slightly dampening realized volatility and adding minor serial correlation.
* **Unobserved CBU intervention timing:** The sterilization ratio CSV requires manual updates from CBU Open Data. Without daily FX auction volumes and reserve intervention logs, the model cannot separate gold-linked flows from remittances, sovereign debt issuance, or fiscal spending.
* **2-state Gaussian HMM assumptions:** The classifier assumes volatility and mean absolute return follow two Gaussian states fitted on the in-sample window. Managed FX returns exhibit fat tails and discrete jumps, so near-zero or near-one state probabilities reflect sharp variance separation rather than literal certainty.
* **Data vendor quirks:** Global series come from Yahoo Finance (`yfinance`), which can occasionally restate historical closes, drop tickers, or shift continuous-futures rollover prices.

## Where This Model Is Useful

| Use Case | Confidence | Notes |
| --- | --- | --- |
| Regime & volatility monitoring | High | Separates calm, managed periods (~4% ann. vol) from shock-absorbing periods (~7%+ ann. vol) as a descriptive measure. |
| Stress-testing lead-lag claims | High | Lag-1 alignment, AR(1) pre-whitening, and BH-FDR show when apparent chart lags are noise or calendar artifacts. |
| Macro sensitivity context | Informational | Rolling 60-day betas to Gold and DXY summarize backward-looking sensitivity and shift across policy regimes. |
| Short-term directional forecasting | Low | Do not use CCF lags or rolling betas to trade or forecast `USD/UZS` 1 to 20 days ahead. OOS results show no tradable edge. |

## Project Structure

```text
uzs-fx-lead-lag-monitor/
├── .github/workflows/daily_pipeline.yml  # Daily 06:00 UTC fetch, tests, build, and commit
├── data/
│   ├── raw/                              # cbu_fx.parquet, global_macro.parquet
│   └── processed/                        # aligned_macro.parquet, adf_summary.json, analysis_results.json
├── src/
│   ├── config.py                         # Paths, tickers, API endpoints, and constants
│   ├── ingest_cbu.py                     # CBU JSON archive and incremental updater
│   ├── ingest_global.py                  # yfinance fetcher (GC=F, DX-Y.NYB, BZ=F, AUDUSD=X)
│   ├── data_quality.py                   # Schema, null, outlier, and look-ahead guards
│   ├── clean_align.py                    # DuckDB SQL alignment, log returns, ADF tests
│   ├── analysis.py                       # AR(1) pre-whitening, CCF, BH-FDR, Granger, HMM
│   └── build_dashboard.py                # Static Plotly dashboard generator (docs/index.html)
├── docs/index.html                       # Live GitHub Pages dashboard
├── notebooks/exploration.ipynb           # Scratchpad for exploring processed outputs
├── tests/test_pipeline.py                # Schema, alignment, math, and UI tests
├── pyproject.toml                        # pytest pythonpath configuration
└── requirements.txt
```

## Acknowledgements

* **Central Bank of Uzbekistan (CBU):** Public FX archive and Open Data disclosures on the Principle of Neutrality and domestic gold purchases.
* **Yahoo Finance / `yfinance`:** Historical and daily closes for `GC=F`, `DX-Y.NYB`, `BZ=F`, and `AUDUSD=X`.
* **Open-source Python stack:** `duckdb`, `pandas`, `numpy`, `scipy`, `statsmodels`, `hmmlearn`, `plotly`, and `pytest`.
* **Methodological references:** Haugh (1976) on cross-correlation of pre-whitened residuals, and Benjamini & Hochberg (1995) on false discovery rate (FDR) control.
* **AI usage:** Gemini Helium and Gemini Neon models assisted with code generation; all tests and outputs were reviewed and verified by the author.
