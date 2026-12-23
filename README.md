# UZS FX & Commodities Lead-Lag Monitor

This project checks whether global gold prices, the US dollar index (DXY), and oil move *before* the Uzbekistani som (UZS) does. It pulls fresh data every day, runs the statistical tests, flags high-volatility regimes with a 2-state Hidden Markov Model, and updates a live static dashboard on GitHub Pages.

## Why This Matters (The CBU Gold Loop)

Uzbekistan is a major gold producer, and the Central Bank of Uzbekistan (CBU) operates under what it calls the **Principle of Neutrality**:

1. The CBU buys newly mined gold from domestic producers (like Navoi and Almalyk) and pays them in newly printed UZS.
2. To keep that extra cash from causing inflation, the CBU sells about the same dollar value of USD into the local FX market.
3. Because settlement, reserve buffers, and FX auctions take time, UZS reacts slower to global gold price changes than free-floating commodity currencies like the Australian dollar (benchmarked here as **USD/AUD** so both pairs move in the same direction when the local currency weakens).

## What We Found So Far

The raw return charts sometimes make it look like gold predicts UZS two weeks out. Once we pre-whiten the series with an AR(1) filter and adjust for multiple testing across 21 lags using Benjamini-Hochberg FDR, **that lag largely disappears**. Right now, there is no statistically strong, tradable lead-lag signal from gold to UZS in the out-of-sample window. The dashboard tracks this honestly rather than forcing a pattern.

## How We Keep the Data Honest

* **No peeking into the future:** CBU daily fixings in Tashkent (UTC+5) come out before US markets close. Every CBU date is strictly matched to the most recent global close from the *prior* trading day (`global_source_date < cbu_date`).
* **Handling holidays:** Global market holidays are forward-filled for up to 3 trading days. Anything missing beyond that is dropped.
* **Stationary math:** All correlations, Granger tests, rolling betas, and HMM inputs use log returns instead of raw prices.
* **Quote alignment:** Both `USD/UZS` and the `USD/AUD` benchmark follow the same rule—higher numbers mean a weaker local currency against the US dollar.
* **Out-of-sample split:** Models and AR(1) filters are fitted only on the first 70% of the data and tested on the most recent 30%.

## Limitations & Assumptions

* **Linear, univariate pre-whitening:** The AR(1) filter only removes first-order autocorrelation in each series separately. It assumes linear dynamics and will miss higher-order serial dependence, structural breaks, or nonlinear threshold effects (for example, CBU intervening only after a move exceeds a certain band).
* **Non-synchronous closing timestamps:** Global futures (`GC=F`, `BZ=F`, `DX-Y.NYB`) and FX markets close at different cutoffs than Tashkent CBU fixings (UTC+5). Even with the 1-day lag guard, a sharp `k=1` spike on liquid benchmarks like `USD/AUD` shows that timestamp misalignment can mimic a 1-day lead-lag effect.
* **Official fixing vs. market clearing rate:** The pipeline uses the CBU official daily fixing, which reflects a managed FX regime rather than continuous intraday order flow. It does not capture bid-ask spreads, bank-level quotes, or intraday liquidity crunches.
* **Small out-of-sample window:** With roughly 149 trading days (~7 months) in the 30% OOS split, the pointwise 95% confidence band is wide (`±0.161`). Weak-to-moderate economic relationships may fail to clear the statistical bar simply due to low sample power.
* **Forward-filling holiday gaps:** Filling missing global dates for up to 3 trading days assumes zero return on those days, which slightly dampens realized volatility and introduces minor artificial autocorrelation.
* **Unobserved CBU intervention timing:** The sterilization ratio hook (`USD Sold / Gold Purchased`) requires manual CSV updates from CBU Open Data. Without daily FX auction volumes and reserve intervention logs, the model cannot directly separate gold-driven flows from remittances, sovereign debt issuance, or fiscal spending.
* **2-state Gaussian HMM assumptions:** The regime classifier assumes volatility and mean absolute return follow two Gaussian states fitted strictly on the in-sample period. In reality, managed FX moves have fat tails and discrete jumps, and near-zero/near-100% probabilities reflect sharp variance separation rather than literal certainty (displayed as `<0.1%` or `>99.9%`).
* **Data vendor quirks:** Global series are pulled from Yahoo Finance (`yfinance`), which can occasionally restate historical closes, drop tickers, or report slightly different contract rollover prices for continuous futures.

## Where This Model Is Useful (and at What Confidence)

* **High confidence — Regime & volatility monitoring:** Tracking whether USD/UZS is sitting in a calm, managed regime (~4% annualized vol) versus a shock-absorbing/high-vol state (~7%+ annualized vol) is reliable as a descriptive risk lens.
* **High confidence — Falsifying naive narratives:** The strict alignment, pre-whitening, and Benjamini-Hochberg FDR checks are well-suited for showing when an apparent chart pattern is actually noise or a calendar artifact.
* **Low confidence — Short-term directional forecasting:** Do **not** use the cross-correlation lags or rolling betas to time daily USD/UZS trades or predict exact exchange rates 1–20 days ahead. The out-of-sample results do not support a tradable edge.
* **Informational only — Macro context:** Rolling 60-day betas to Gold and DXY help frame broad macro sensitivity over multi-month windows, but they are backward-looking and shift quickly across policy regimes.

## Acknowledgements

* **Central Bank of Uzbekistan (CBU):** Public FX archive and Open Data disclosures on the Principle of Neutrality and domestic gold operations.
* **Yahoo Finance / `yfinance`:** Free historical and daily pricing for global macro benchmarks (`GC=F`, `DX-Y.NYB`, `BZ=F`, `AUDUSD=X`).
* **Open-source Python stack:** Built with `duckdb`, `pandas`, `numpy`, `statsmodels`, `hmmlearn`, `plotly`, and `pytest`.
* **Methodological references:** Haugh (1976) on cross-correlation of pre-whitened residuals, and Benjamini & Hochberg (1995) on false discovery rate (FDR) control.
* **AI usage:** Gemini Helium, Gemini neon models were used in this project to assist with the code, but all the tests and results were checked and tested by the author.

## Project Structure

```text
uzs-fx-lead-lag-monitor/
├── .github/workflows/daily_pipeline.yml  # Runs daily at 06:00 UTC, tests, and commits updates
├── data/
│   ├── raw/                              # Raw CBU FX and global macro Parquet files
│   └── processed/                        # Aligned dataset, ADF checks, and analysis JSON
├── src/
│   ├── config.py                         # Paths, tickers, API endpoints, and settings
│   ├── ingest_cbu.py                     # Fetches CBU exchange rate archive and daily updates
│   ├── ingest_global.py                  # Pulls Gold, DXY, Brent, and AUD data via yfinance
│   ├── data_quality.py                   # Checks schemas, nulls, outliers, and look-ahead leaks
│   ├── clean_align.py                    # DuckDB SQL alignment, log returns, and ADF tests
│   ├── analysis.py                       # AR(1) pre-whitening, CCF, BH-FDR, Granger, HMM
│   └── build_dashboard.py                # Generates the static HTML dashboard (docs/index.html)
├── docs/index.html                       # Live GitHub Pages site
├── notebooks/exploration.ipynb           # Scratchpad for digging into the numbers
├── tests/test_pipeline.py                # Automated tests for math and data rules
└── requirements.txt
```