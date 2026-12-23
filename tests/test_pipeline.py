"""Unit and integration tests for schema, econometric rigor, alignment, and UI."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import compute_sterilization_coefficient, format_prob_pct
from src.config import (
    ADF_SUMMARY_PATH,
    ALIGNED_MACRO_PATH,
    ANALYSIS_RESULTS_PATH,
    CBU_RAW_PATH,
    DASHBOARD_HTML_PATH,
    GLOBAL_RAW_PATH,
    MAX_CCF_LAG,
    PROJECT_ROOT,
)
from src.data_quality import (
    check_no_lookahead_bias,
    flag_outliers,
    validate_cbu_schema,
    validate_global_schema,
)


def _assert_no_nan_or_inf(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_validate_cbu_schema_real_and_negative_cases() -> None:
    cbu_df = pd.read_parquet(CBU_RAW_PATH)
    validate_cbu_schema(cbu_df)

    dup = pd.concat([cbu_df, cbu_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_cbu_schema(dup)

    bad_rate = cbu_df.copy()
    bad_rate.loc[bad_rate.index[0], "rate_per_unit"] = 0.0
    with pytest.raises(ValueError, match="rate_per_unit"):
        validate_cbu_schema(bad_rate)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_cbu_schema(cbu_df.drop(columns=["rate_per_unit"]))


def test_validate_global_schema_real_and_negative_cases() -> None:
    global_df = pd.read_parquet(GLOBAL_RAW_PATH)
    validate_global_schema(global_df)

    dup = pd.concat([global_df, global_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_global_schema(dup)

    bad_px = global_df.copy()
    first_valid = bad_px["gold"].first_valid_index()
    assert first_valid is not None
    bad_px.loc[first_valid, "gold"] = -1.0
    with pytest.raises(ValueError, match="non-positive"):
        validate_global_schema(bad_px)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_global_schema(global_df.drop(columns=["audusd"]))


def test_no_lookahead_bias_real_and_synthetic() -> None:
    aligned = pd.read_parquet(ALIGNED_MACRO_PATH)
    check_no_lookahead_bias(aligned)

    bad = aligned.head(5).copy()
    bad.loc[bad.index[0], "global_source_date"] = bad.loc[bad.index[0], "date"]
    with pytest.raises(ValueError, match="Look-ahead bias"):
        check_no_lookahead_bias(bad)


def test_flag_outliers_logs_without_dropping() -> None:
    values = [0.001, -0.001, 0.002, -0.002, 0.0005, -0.0005] * 10
    values.append(0.50)
    s = pd.Series(values, name="synthetic_ret")
    mask = flag_outliers(s, z_thresh=6.0)
    assert len(mask) == len(s)
    assert bool(mask.iloc[-1]) is True
    assert int(mask.sum()) == 1


def test_alignment_quote_direction_and_stationarity() -> None:
    aligned = pd.read_parquet(ALIGNED_MACRO_PATH)
    assert not aligned.empty
    assert int(aligned["date"].duplicated().sum()) == 0
    assert aligned["usd_uzs"].notna().all()

    # Exact log-return formula
    expected_uzs_ret = np.log(aligned["usd_uzs"] / aligned["usd_uzs"].shift(1))
    pd.testing.assert_series_equal(
        aligned["ret_usd_uzs"].iloc[1:],
        expected_uzs_ret.iloc[1:],
        check_names=False,
        atol=1e-12,
    )

    # Quote-direction alignment: USD/AUD is exact reciprocal of AUD/USD
    assert "usdaud" in aligned.columns and "ret_usdaud" in aligned.columns
    pd.testing.assert_series_equal(
        aligned["ret_usdaud"].iloc[1:],
        -aligned["ret_audusd"].iloc[1:],
        check_names=False,
        atol=1e-12,
    )

    adf = json.loads(ADF_SUMMARY_PATH.read_text(encoding="utf-8"))
    for series_name in ["usd_uzs", "gold", "dxy", "brent", "audusd", "usdaud"]:
        p_val = adf[series_name]["log_return"]["p_value"]
        assert p_val is not None and p_val < 0.05, (
            f"Log return series {series_name} failed 5% ADF stationarity: p={p_val}"
        )


def test_probability_formatting_avoids_false_certainty() -> None:
    assert format_prob_pct(0.0) == "<0.1%"
    assert format_prob_pct(0.0004) == "<0.1%"
    assert format_prob_pct(1.0) == ">99.9%"
    assert format_prob_pct(0.9995) == ">99.9%"
    assert format_prob_pct(0.234) == "23.4%"
    assert format_prob_pct(None) == "n/a"


def test_analysis_results_rigor_prewhitening_and_fdr() -> None:
    raw_text = ANALYSIS_RESULTS_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    res = json.loads(raw_text)
    _assert_no_nan_or_inf(res)

    for key in [
        "quote_rule",
        "split_metadata",
        "prewhitening",
        "adf",
        "ccf",
        "ccf_modes",
        "granger",
        "hmm",
        "rolling",
        "sterilization",
        "morning_desk_note",
    ]:
        assert key in res

    # Strict chronological 70/30 split
    split = res["split_metadata"]
    assert split["in_sample_ratio"] == pytest.approx(0.70)
    assert split["is_end"] < split["oos_start"]
    assert split["is_n"] + split["oos_n"] == split["total_n"]

    # AR(1) pre-whitening metadata present & finite
    assert "ret_usd_uzs" in res["prewhitening"]["series"]
    assert "phi" in res["prewhitening"]["series"]["ret_usd_uzs"]

    # Both pre-whitened and raw CCF modes present with BH-FDR & joint Q(1-20)
    for mode in ("prewhitened", "raw"):
        assert mode in res["ccf_modes"]
        for pair in ("gold_to_usd_uzs", "gold_to_usdaud"):
            for part in ("in_sample", "out_of_sample"):
                block = res["ccf_modes"][mode][pair][part]
                assert block["lags"] == list(range(MAX_CCF_LAG + 1))
                assert len(block["correlations"]) == MAX_CCF_LAG + 1
                assert len(block["raw_p_values"]) == MAX_CCF_LAG + 1
                assert len(block["fdr_p_values"]) == MAX_CCF_LAG + 1
                assert block["conf_band_95"] is not None and block["conf_band_95"] > 0
                assert block["joint_q_p_value"] is not None
                assert block["max_pos_lag"] is not None
                assert block["max_neg_lag"] is not None
                assert "detected" in block["nonsync_close_warning"]

    # Quote-aligned Granger causality entries with BH-FDR
    for label in ["Gold -> USD/UZS", "USD/UZS -> Gold", "DXY -> USD/UZS", "Gold -> USD/AUD"]:
        assert label in res["granger"]
        assert res["granger"][label]["full"]["min_p_value"] is not None
        assert res["granger"][label]["full"]["min_fdr_p_value"] is not None

    # HMM ordered states
    s0 = res["hmm"]["state_stats"]["0"]["mean_daily_vol"]
    s1 = res["hmm"]["state_stats"]["1"]["mean_daily_vol"]
    assert s0 is not None and s1 is not None
    assert s0 <= s1
    assert set(res["hmm"]["timeline"]["states"]).issubset({0, 1})

    # Morning Desk Note fields & bounded prob display
    note = res["morning_desk_note"]
    assert note["current_high_vol_prob_display"] != "0.0%"
    for key in ["latest_date", "current_regime", "latest_60d_gold_beta", "last_run_utc", "oos_min_fdr_p"]:
        assert key in note and note[key] is not None


def test_sterilization_coefficient_math() -> None:
    out = compute_sterilization_coefficient(
        usd_sold_mn=500.0,
        gold_purchased_uzs_bn=6000.0,
        avg_usd_uzs_rate=12000.0,
    )
    assert out["gold_purchased_usd_mn"] == pytest.approx(500.0)
    assert out["sterilization_coefficient"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        compute_sterilization_coefficient(-10.0, 100.0, 12000.0)


def test_institutional_dashboard_and_workflow_artifacts() -> None:
    html_text = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    assert len(html_text) > 8000

    # No false hard 0.0% probability display
    assert "P(High-Vol): 0.0%" not in html_text
    assert "P(high-vol)=0.0%" not in html_text

    # Econometric & quote-alignment markers
    assert "↑ = weaker local FX vs. USD".lower() in html_text.lower()
    assert "IS 95%:" in html_text
    assert "OOS 95%:" in html_text
    assert "AR(1) Pre-Whitened" in html_text
    assert "Raw Returns" in html_text
    assert "BH-FDR" in html_text
    assert "NON-SYNC" in html_text

    # Pitch-black Bloomberg Terminal palette & typography
    for token in (
        "#000000",
        "#0A0A0A",
        "#121212",
        "#262626",
        "#333333",
        "#F2F2F2",
        "#808080",
        "#FF9900",
        "#00BFFF",
        "#00C805",
        "#FF3B30",
    ):
        assert token in html_text, f"Missing terminal token: {token}"
    assert "#2F81F7" not in html_text
    assert "tabular-nums" in html_text
    assert "displayModeBar: false" in html_text

    # Live Google Fonts CSS2 URL (no local saved-webpage relative paths)
    assert "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" in html_text
    assert "_files/css2" not in html_text

    # Dynamic warning strip synced inside renderCCF()
    assert 'id="ccf-warn-strip"' in html_text
    assert 'getElementById("ccf-warn-strip")' in html_text

    # Unambiguous HMM table rows & OOS split chart annotations
    assert "HMM S0 Managed" in html_text
    assert "HMM S1 Shock-Abs" in html_text
    assert "OOS SPLIT" in html_text

    # No Plotly binary bdata encoding or null-x dummy Trace 0 breaking date axes
    assert '"bdata"' not in html_text
    assert '"x":[null]' not in html_text
    assert '"type":"date"' in html_text

    # Charts & Summary Diagnostics table columns
    for cid in ('id="chart-ccf"', 'id="chart-overlay-120d"', 'id="chart-rolling"', 'id="chart-hmm"'):
        assert cid in html_text
    for col in ("Metric", "IS Value", "OOS Value", "FDR p-val", "Status"):
        assert col in html_text

    wf_path = PROJECT_ROOT / ".github" / "workflows" / "daily_pipeline.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "0 6 * * *" in wf_text
    assert "workflow_dispatch" in wf_text
    assert "contents: write" in wf_text
    assert "pytest" in wf_text
