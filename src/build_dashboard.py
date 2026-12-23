"""Generate a pitch-black Bloomberg Terminal macro-desk dashboard at docs/index.html.

Visual system:
- Canvas: #000000 (pitch black), flat surface: #0A0A0A, alt row: #121212
- Hairline borders: #262626 (#333333 table header underline)
- Primary ink: #F2F2F2, muted terminal gray: #808080
- Accents: Amber #FF9900 (primary/OOS/active toggle), Cyan #00BFFF (IS/quote rule/spot),
  Green #00C805 (Confirmed/Stationary tags), Red #FF3B30 (sig. negative breach/high risk)
- Benchmarks (USD/AUD): #737373 dashed (IS), #4D4D4D dotted (OOS)
- IBM Plex Sans for labels/headings; JetBrains Mono (tabular-nums) for all numeric telemetry
- Zero drop shadows, zero glowing cards, zero gradients, zero emojis
"""

from __future__ import annotations

import html
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    ALIGNED_MACRO_PATH,
    ANALYSIS_RESULTS_PATH,
    DASHBOARD_HTML_PATH,
    DOCS_DIR,
)

LOGGER = logging.getLogger(__name__)

# Pitch-Black Bloomberg Terminal Palette
CANVAS_BG = "#000000"
SURFACE_BG = "#0A0A0A"
ROW_ALT_BG = "#121212"
BORDER = "#262626"
BORDER_STRONG = "#333333"
TEXT_PRIMARY = "#F2F2F2"
TEXT_MUTED = "#808080"

AMBER = "#FF9900"
CYAN = "#00BFFF"
GREEN = "#00C805"
RED = "#FF3B30"
AMBER_FILL = "rgba(255, 153, 0, 0.10)"
AMBER_BAND_FILL = "rgba(255, 153, 0, 0.08)"
AMBER_BAND_LINE = "rgba(255, 153, 0, 0.35)"
CYAN_BAND_LINE = "rgba(0, 191, 255, 0.60)"

BENCH_IS = "#737373"
BENCH_OOS = "#4D4D4D"
GRID_COLOR = "rgba(255, 255, 255, 0.06)"
ZERO_LINE = "rgba(255, 255, 255, 0.22)"

MONO_FONT = "JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SANS_FONT = "IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _fmt_num(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
        if not math.isfinite(f):
            return "n/a"
        return f"{f:{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_prob_pct(prob: Any) -> str:
    if prob is None:
        return "n/a"
    try:
        p = float(prob)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p * 100.0:.1f}%"


def _fmt_pval(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        p = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _build_ccf_payload_for_mode(mode_data: dict[str, Any], mode_label: str) -> dict[str, Any]:
    """Build Plotly traces, layout, and breach summary for a single CCF mode."""
    gu_is = mode_data["gold_to_usd_uzs"]["in_sample"]
    gu_oos = mode_data["gold_to_usd_uzs"]["out_of_sample"]
    ga_is = mode_data["gold_to_usdaud"]["in_sample"]
    ga_oos = mode_data["gold_to_usdaud"]["out_of_sample"]

    lags = gu_is["lags"]
    band_is = gu_is["conf_band_95"]
    band_oos = gu_oos["conf_band_95"]

    def _breach_markers(
        block: dict[str, Any],
        color: str,
        name: str,
        use_red_for_neg_fdr: bool = False,
    ) -> list[dict[str, Any]]:
        raw_x, raw_y, raw_text = [], [], []
        fdr_pos_x, fdr_pos_y, fdr_pos_text = [], [], []
        fdr_neg_x, fdr_neg_y, fdr_neg_text = [], [], []
        band = block["conf_band_95"]
        if band is None:
            return []
        for lag, c, rp, fp in zip(
            block["lags"],
            block["correlations"],
            block["raw_p_values"],
            block["fdr_p_values"],
        ):
            if c is None:
                continue
            if fp is not None and fp < 0.05:
                txt = f"k={lag} | r={c:+.3f} | raw p={_fmt_pval(rp)} | FDR q={_fmt_pval(fp)} [FDR < 5%]"
                if use_red_for_neg_fdr and c < 0:
                    fdr_neg_x.append(lag)
                    fdr_neg_y.append(c)
                    fdr_neg_text.append(txt)
                else:
                    fdr_pos_x.append(lag)
                    fdr_pos_y.append(c)
                    fdr_pos_text.append(txt)
            elif abs(c) > band:
                raw_x.append(lag)
                raw_y.append(c)
                raw_text.append(
                    f"k={lag} | r={c:+.3f} | raw p={_fmt_pval(rp)} | FDR q={_fmt_pval(fp)} [raw only]"
                )
        out = []
        if raw_x:
            out.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": raw_x,
                    "y": raw_y,
                    "showlegend": False,
                    "hoverinfo": "text",
                    "hovertext": raw_text,
                    "name": f"{name} (raw breach)",
                    "marker": {
                        "size": 6,
                        "symbol": "circle-open",
                        "color": color,
                        "line": {"width": 1.6, "color": color},
                    },
                }
            )
        if fdr_pos_x:
            out.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": fdr_pos_x,
                    "y": fdr_pos_y,
                    "showlegend": False,
                    "hoverinfo": "text",
                    "hovertext": fdr_pos_text,
                    "name": f"{name} (FDR < 5%)",
                    "marker": {
                        "size": 6.5,
                        "symbol": "diamond",
                        "color": color,
                        "line": {"width": 0.8, "color": TEXT_PRIMARY},
                    },
                }
            )
        if fdr_neg_x:
            out.append(
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": fdr_neg_x,
                    "y": fdr_neg_y,
                    "showlegend": False,
                    "hoverinfo": "text",
                    "hovertext": fdr_neg_text,
                    "name": f"{name} (FDR < 5% neg)",
                    "marker": {
                        "size": 7,
                        "symbol": "diamond",
                        "color": RED,
                        "line": {"width": 0.8, "color": TEXT_PRIMARY},
                    },
                }
            )
        return out

    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "x": lags,
            "y": gu_is["correlations"],
            "name": f"Gold→USD/UZS IS (n={gu_is['n_obs']})",
            "line": {"color": CYAN, "width": 1.85},
            "customdata": list(zip(gu_is["raw_p_values"], gu_is["fdr_p_values"])),
            "hovertemplate": "k=%{x} | r=%{y:+.3f} | p=%{customdata[0]:.3f} | q=%{customdata[1]:.3f}<extra>UZS IS</extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "x": lags,
            "y": gu_oos["correlations"],
            "name": f"Gold→USD/UZS OOS (n={gu_oos['n_obs']})",
            "line": {"color": AMBER, "width": 1.85},
            "customdata": list(zip(gu_oos["raw_p_values"], gu_oos["fdr_p_values"])),
            "hovertemplate": "k=%{x} | r=%{y:+.3f} | p=%{customdata[0]:.3f} | q=%{customdata[1]:.3f}<extra>UZS OOS</extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "x": lags,
            "y": ga_is["correlations"],
            "name": "Gold→USD/AUD IS (bench)",
            "line": {"color": BENCH_IS, "width": 1.4, "dash": "dash"},
            "customdata": list(zip(ga_is["raw_p_values"], ga_is["fdr_p_values"])),
            "hovertemplate": "k=%{x} | r=%{y:+.3f} | p=%{customdata[0]:.3f} | q=%{customdata[1]:.3f}<extra>USD/AUD IS</extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "x": lags,
            "y": ga_oos["correlations"],
            "name": "Gold→USD/AUD OOS (bench)",
            "line": {"color": BENCH_OOS, "width": 1.4, "dash": "dot"},
            "customdata": list(zip(ga_oos["raw_p_values"], ga_oos["fdr_p_values"])),
            "hovertemplate": "k=%{x} | r=%{y:+.3f} | p=%{customdata[0]:.3f} | q=%{customdata[1]:.3f}<extra>USD/AUD OOS</extra>",
        },
    ]
    traces.extend(_breach_markers(gu_is, CYAN, "UZS IS", use_red_for_neg_fdr=True))
    traces.extend(_breach_markers(gu_oos, AMBER, "UZS OOS", use_red_for_neg_fdr=True))
    traces.extend(_breach_markers(ga_is, BENCH_IS, "USD/AUD IS"))
    traces.extend(_breach_markers(ga_oos, BENCH_OOS, "USD/AUD OOS"))

    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "x0": -0.35,
            "x1": 20.35,
            "y0": 0,
            "y1": 0,
            "line": {"color": ZERO_LINE, "width": 1},
        }
    ]
    annotations: list[dict[str, Any]] = []

    if band_oos is not None:
        shapes.append(
            {
                "type": "rect",
                "x0": -0.35,
                "x1": 20.35,
                "y0": -band_oos,
                "y1": band_oos,
                "fillcolor": AMBER_BAND_FILL,
                "line": {"color": AMBER_BAND_LINE, "width": 0.85, "dash": "solid"},
                "layer": "below",
            }
        )
        annotations.append(
            {
                "x": 20.15,
                "y": band_oos,
                "xanchor": "right",
                "yanchor": "bottom",
                "text": f"OOS 95%: ±{band_oos:.3f}",
                "showarrow": False,
                "font": {"family": MONO_FONT, "size": 10, "color": AMBER},
                "bgcolor": "rgba(0, 0, 0, 0.85)",
            }
        )

    if band_is is not None:
        for sign in (1, -1):
            shapes.append(
                {
                    "type": "line",
                    "x0": -0.35,
                    "x1": 20.35,
                    "y0": sign * band_is,
                    "y1": sign * band_is,
                    "line": {"color": CYAN_BAND_LINE, "width": 1, "dash": "dash"},
                    "layer": "below",
                }
            )
        annotations.append(
            {
                "x": 20.15,
                "y": band_is,
                "xanchor": "right",
                "yanchor": "bottom",
                "text": f"IS 95%: ±{band_is:.3f}",
                "showarrow": False,
                "font": {"family": MONO_FONT, "size": 10, "color": CYAN},
                "bgcolor": "rgba(0, 0, 0, 0.85)",
            }
        )

    all_y = [
        v
        for series in (
            gu_is["correlations"],
            gu_oos["correlations"],
            ga_is["correlations"],
            ga_oos["correlations"],
        )
        for v in series
        if v is not None
    ]
    if band_oos is not None:
        all_y.extend([band_oos, -band_oos])
    y_max = max(0.28, max(all_y) + 0.06) if all_y else 0.45
    y_min = min(-0.28, min(all_y) - 0.06) if all_y else -0.45

    layout: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": MONO_FONT, "color": TEXT_MUTED, "size": 10},
        "margin": {"l": 46, "r": 14, "t": 34, "b": 34},
        "height": 300,
        "xaxis": {
            "title": {
                "text": "Lag k (trading days)",
                "font": {"family": SANS_FONT, "size": 10, "color": TEXT_MUTED},
                "standoff": 6,
            },
            "range": [-0.35, 20.35],
            "dtick": 2,
            "gridcolor": GRID_COLOR,
            "gridwidth": 1,
            "zeroline": False,
            "tickfont": {"family": MONO_FONT, "size": 10, "color": TEXT_MUTED},
            "linecolor": BORDER,
            "mirror": False,
        },
        "yaxis": {
            "title": {
                "text": "Corr (r)",
                "font": {"family": SANS_FONT, "size": 10, "color": TEXT_MUTED},
                "standoff": 4,
            },
            "range": [round(y_min, 3), round(y_max, 3)],
            "gridcolor": GRID_COLOR,
            "gridwidth": 1,
            "zeroline": False,
            "tickfont": {"family": MONO_FONT, "size": 10, "color": TEXT_MUTED},
            "linecolor": BORDER,
        },
        "legend": {
            "orientation": "h",
            "x": 0.0,
            "xanchor": "left",
            "y": 1.13,
            "yanchor": "top",
            "font": {"family": SANS_FONT, "size": 10.5, "color": TEXT_PRIMARY},
            "bgcolor": "rgba(0,0,0,0)",
            "itemwidth": 26,
        },
        "shapes": shapes,
        "annotations": annotations,
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": CANVAS_BG,
            "bordercolor": AMBER,
            "font": {"family": MONO_FONT, "size": 10.5, "color": TEXT_PRIMARY},
        },
    }

    return {
        "mode_label": mode_label,
        "traces": traces,
        "layout": layout,
        "telemetry": {
            "oos_pos_k": gu_oos["max_pos_lag"],
            "oos_pos_r": _fmt_num(gu_oos["max_pos_corr"], "+.3f"),
            "oos_pos_q": _fmt_pval(gu_oos["max_pos_fdr_p"]),
            "oos_neg_k": gu_oos["max_neg_lag"],
            "oos_neg_r": _fmt_num(gu_oos["max_neg_corr"], "+.3f"),
            "oos_neg_q": _fmt_pval(gu_oos["max_neg_fdr_p"]),
            "oos_min_q": _fmt_pval(gu_oos["min_fdr_p_value"]),
            "oos_q_p": _fmt_pval(gu_oos["joint_q_p_value"]),
            "oos_status": gu_oos["status"],
            "is_neg_k": gu_is["max_neg_lag"],
            "is_neg_r": _fmt_num(gu_is["max_neg_corr"], "+.3f"),
            "is_q_p": _fmt_pval(gu_is["joint_q_p_value"]),
            "bench_k": ga_oos["max_neg_lag"],
            "bench_r": _fmt_num(ga_oos["max_neg_corr"], "+.3f"),
            "bench_q": _fmt_pval(ga_oos["max_neg_fdr_p"]),
            "nonsync": ga_oos["nonsync_close_warning"]["detected"],
            "nonsync_msg": ga_oos["nonsync_close_warning"]["message"],
        },
    }


def _build_overlay_120d_figure(aligned_df: pd.DataFrame, results: dict[str, Any]) -> go.Figure:
    """Trailing 120d normalized (Base=100) USD/UZS vs. Gold with HMM High-Vol bands."""
    tail = aligned_df.tail(120).copy().reset_index(drop=True)
    tail["date"] = tail["date"].astype(str)
    uzs_norm = [
        round(float(v), 4)
        for v in (100.0 * tail["usd_uzs"].astype(float) / float(tail["usd_uzs"].iloc[0])).tolist()
    ]
    gold_norm = [
        round(float(v), 4)
        for v in (100.0 * tail["gold"].astype(float) / float(tail["gold"].iloc[0])).tolist()
    ]

    tl = results["hmm"]["timeline"]
    state_map = dict(zip(tl["dates"], tl["states"]))
    dates = [str(d) for d in tail["date"].tolist()]
    states = [state_map.get(d, 0) for d in dates]

    fig = go.Figure()

    seg_start = 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or states[i] != states[seg_start]:
            if states[seg_start] == 1:
                end_idx = min(i, len(dates) - 1)
                fig.add_vrect(
                    x0=dates[seg_start],
                    x1=dates[end_idx],
                    fillcolor=AMBER_FILL,
                    layer="below",
                    line_width=0,
                )
            seg_start = i

    fig.add_hline(y=100.0, line_color=ZERO_LINE, line_width=1, line_dash="dot")

    # Add real data traces first so Plotly infers date x-axis cleanly (no bdata, no null-x Trace 0)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=uzs_norm,
            mode="lines",
            name="USD/UZS (base=100)",
            line=dict(color=CYAN, width=1.8),
            hovertemplate="%{x} | USD/UZS: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=gold_norm,
            mode="lines",
            name="Gold GC=F (base=100)",
            line=dict(color=AMBER, width=1.6),
            hovertemplate="%{x} | Gold: %{y:.2f}<extra></extra>",
        )
    )
    if dates:
        fig.add_trace(
            go.Scatter(
                x=[dates[0]],
                y=[None],
                mode="markers",
                marker=dict(size=8, symbol="square", color="rgba(255, 153, 0, 0.35)"),
                name="HMM High-Vol",
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO_FONT, color=TEXT_MUTED, size=10),
        margin=dict(l=44, r=12, t=30, b=28),
        height=262,
        xaxis=dict(type="date", gridcolor=GRID_COLOR, linecolor=BORDER, tickfont=dict(size=9.5)),
        yaxis=dict(
            title=dict(text="Index (100)", font=dict(family=SANS_FONT, size=10, color=TEXT_MUTED)),
            gridcolor=GRID_COLOR,
            linecolor=BORDER,
            tickfont=dict(size=9.5),
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.15,
            yanchor="top",
            font=dict(family=SANS_FONT, size=10, color=TEXT_PRIMARY),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=CANVAS_BG,
            bordercolor=AMBER,
            font=dict(family=MONO_FONT, size=10, color=TEXT_PRIMARY),
        ),
    )
    return fig


def _build_rolling_figure(results: dict[str, Any]) -> go.Figure:
    rolling = results["rolling"]
    split_date = results["split_metadata"]["split_date"]
    dates = [str(d) for d in rolling["dates"]]
    gold_beta = [float(v) if v is not None else None for v in rolling["gold_beta"]]
    dxy_beta = [float(v) if v is not None else None for v in rolling["dxy_beta"]]
    gold_corr = [float(v) if v is not None else None for v in rolling["gold_corr"]]
    dxy_corr = [float(v) if v is not None else None for v in rolling["dxy_corr"]]
    win = rolling["window"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            f"ROLLING {win}D BETA VS. USD/UZS",
            f"ROLLING {win}D CORRELATION VS. USD/UZS",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=gold_beta,
            name="Gold",
            line=dict(color=AMBER, width=1.6),
            hovertemplate="%{x} | Gold β=%{y:+.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=dxy_beta,
            name="DXY",
            line=dict(color=CYAN, width=1.6),
            hovertemplate="%{x} | DXY β=%{y:+.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=gold_corr,
            name="Gold r",
            showlegend=False,
            line=dict(color=AMBER, width=1.5, dash="dot"),
            hovertemplate="%{x} | Gold r=%{y:+.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=dxy_corr,
            name="DXY r",
            showlegend=False,
            line=dict(color=CYAN, width=1.5, dash="dot"),
            hovertemplate="%{x} | DXY r=%{y:+.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    for r in (1, 2):
        fig.add_hline(y=0, line_color=ZERO_LINE, line_width=1, row=r, col=1)
        fig.add_vline(
            x=split_date,
            line_dash="dash",
            line_color="rgba(255, 153, 0, 0.70)",
            line_width=1.1,
            row=r,
            col=1,
        )

    fig.update_annotations(font=dict(family=SANS_FONT, size=10, color=TEXT_MUTED))
    fig.add_annotation(
        x=split_date,
        y=0.98,
        yref="paper",
        xanchor="left",
        xshift=4,
        text=f"OOS SPLIT {split_date}",
        showarrow=False,
        font=dict(family=MONO_FONT, size=9, color=AMBER),
        bgcolor="rgba(0, 0, 0, 0.80)",
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO_FONT, color=TEXT_MUTED, size=10),
        margin=dict(l=46, r=12, t=38, b=28),
        height=310,
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.14,
            yanchor="top",
            font=dict(family=SANS_FONT, size=10, color=TEXT_PRIMARY),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=CANVAS_BG,
            bordercolor=AMBER,
            font=dict(family=MONO_FONT, size=10, color=TEXT_PRIMARY),
        ),
    )
    fig.update_xaxes(type="date", gridcolor=GRID_COLOR, linecolor=BORDER)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor=BORDER, zeroline=False)
    return fig


def _build_hmm_figure(aligned_df: pd.DataFrame, results: dict[str, Any]) -> go.Figure:
    tl = results["hmm"]["timeline"]
    split_date = results["split_metadata"]["split_date"]
    spot_map = dict(
        zip(
            [str(d) for d in aligned_df["date"].astype(str).tolist()],
            [float(v) for v in aligned_df["usd_uzs"].astype(float).tolist()],
        )
    )
    dates = [str(d) for d in tl["dates"]]
    states = [int(s) for s in tl["states"]]
    probs = [float(p) if p is not None else None for p in tl["prob_high_vol"]]
    spots = [float(spot_map[d]) if d in spot_map else None for d in dates]
    prob_texts = [_fmt_prob_pct(p) for p in probs]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if dates:
        seg_start = 0
        for i in range(1, len(dates) + 1):
            if i == len(dates) or states[i] != states[seg_start]:
                if states[seg_start] == 1:
                    end_idx = min(i, len(dates) - 1)
                    fig.add_vrect(
                        x0=dates[seg_start],
                        x1=dates[end_idx],
                        fillcolor=AMBER_FILL,
                        layer="below",
                        line_width=0,
                    )
                seg_start = i

    # Add real data traces first so Plotly infers date x-axis cleanly (no null-x Trace 0)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=spots,
            mode="lines",
            name="USD/UZS Spot",
            line=dict(color=CYAN, width=1.6),
            hovertemplate="%{x} | USD/UZS: %{y:,.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=probs,
            mode="lines",
            name="P(High-Vol)",
            customdata=prob_texts,
            line=dict(color=AMBER, width=1.2, dash="dot"),
            hovertemplate="%{x} | P(High-Vol): %{customdata}<extra></extra>",
        ),
        secondary_y=True,
    )
    if dates:
        fig.add_trace(
            go.Scatter(
                x=[dates[0]],
                y=[None],
                mode="markers",
                marker=dict(size=8, symbol="square", color="rgba(255, 153, 0, 0.35)"),
                name="Shock-Absorbing (High-Vol)",
                hoverinfo="skip",
            ),
            secondary_y=False,
        )
    fig.add_vline(
        x=split_date,
        line_dash="dash",
        line_color="rgba(255, 153, 0, 0.70)",
        line_width=1.1,
    )
    fig.add_annotation(
        x=split_date,
        y=0.98,
        yref="paper",
        xanchor="left",
        xshift=4,
        text=f"OOS SPLIT {split_date}",
        showarrow=False,
        font=dict(family=MONO_FONT, size=9, color=AMBER),
        bgcolor="rgba(0, 0, 0, 0.80)",
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO_FONT, color=TEXT_MUTED, size=10),
        margin=dict(l=54, r=42, t=38, b=28),
        height=310,
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.14,
            yanchor="top",
            font=dict(family=SANS_FONT, size=10, color=TEXT_PRIMARY),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=CANVAS_BG,
            bordercolor=AMBER,
            font=dict(family=MONO_FONT, size=10, color=TEXT_PRIMARY),
        ),
    )
    fig.update_xaxes(type="date", gridcolor=GRID_COLOR, linecolor=BORDER)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor=BORDER, secondary_y=False)
    fig.update_yaxes(
        range=[0, 1.05],
        tickformat=".0%",
        showgrid=False,
        linecolor=BORDER,
        secondary_y=True,
    )
    return fig


def _compute_hmm_split_stats(results: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Compute true IS vs. OOS share and annualized vol for HMM states 0 and 1."""
    split_date = results["split_metadata"]["split_date"]
    tl = results["hmm"]["timeline"]
    dates = tl["dates"]
    states = tl["states"]
    vols = tl["realized_vol"]

    out: dict[str, dict[str, str]] = {"0": {}, "1": {}}
    for part_name, cond in (
        ("is", lambda d: d <= split_date),
        ("oos", lambda d: d > split_date),
    ):
        part_items = [(st, v) for d, st, v in zip(dates, states, vols) if cond(d)]
        total = len(part_items)
        for sid in (0, 1):
            sub_vols = [v for st, v in part_items if st == sid and v is not None]
            count = sum(1 for st, _ in part_items if st == sid)
            share = (100.0 * count / total) if total > 0 else 0.0
            if sub_vols:
                ann_vol_pct = float(np.mean(sub_vols)) * math.sqrt(252.0) * 100.0
                out[str(sid)][part_name] = f"{share:.1f}% / {ann_vol_pct:.2f}%"
            else:
                out[str(sid)][part_name] = f"{share:.1f}% / —"
    return out


def _build_diagnostics_rows_html(results: dict[str, Any]) -> str:
    """Build dense Bloomberg-style Summary Diagnostics table rows:
    Metric | IS Value | OOS Value | FDR p-val | Status
    """
    pw = results["ccf_modes"]["prewhitened"]
    gu_is = pw["gold_to_usd_uzs"]["in_sample"]
    gu_oos = pw["gold_to_usd_uzs"]["out_of_sample"]
    ga_is = pw["gold_to_usdaud"]["in_sample"]
    ga_oos = pw["gold_to_usdaud"]["out_of_sample"]
    gr = results["granger"]
    adf = results["adf"]
    hmm_full = results["hmm"]["state_stats"]
    hmm_split = _compute_hmm_split_stats(results)

    def _status_tag(label: str, kind: str = "muted") -> str:
        return f'<span class="tag tag-{kind}">{html.escape(label)}</span>'

    def _granger_status(block: dict[str, Any]) -> str:
        if block.get("fdr_significant_5pct"):
            return _status_tag("Confirmed", "ok")
        if block.get("significant_5pct"):
            return _status_tag("Raw Only", "warn")
        return _status_tag("Noisy / Insig.", "muted")

    rows = [
        (
            "CCF Neg. Trough (Gold→UZS, AR1)",
            f"k={gu_is['max_neg_lag']} ({_fmt_num(gu_is['max_neg_corr'], '+.3f')})",
            f"k={gu_oos['max_neg_lag']} ({_fmt_num(gu_oos['max_neg_corr'], '+.3f')})",
            _fmt_pval(gu_oos["max_neg_fdr_p"]),
            _status_tag("Confirmed", "ok") if gu_oos["max_neg_fdr_sig"] else _status_tag("Noisy / Insig.", "muted"),
        ),
        (
            "CCF Pos. Spike (Gold→UZS, AR1)",
            f"k={gu_is['max_pos_lag']} ({_fmt_num(gu_is['max_pos_corr'], '+.3f')})",
            f"k={gu_oos['max_pos_lag']} ({_fmt_num(gu_oos['max_pos_corr'], '+.3f')})",
            _fmt_pval(gu_oos["max_pos_fdr_p"]),
            _status_tag("Confirmed", "ok") if gu_oos["max_pos_fdr_sig"] else _status_tag("Noisy / Insig.", "muted"),
        ),
        (
            "Joint Haugh-Box Q(1–20) UZS",
            f"Q={_fmt_num(gu_is['joint_q_stat'], '.2f')}",
            f"Q={_fmt_num(gu_oos['joint_q_stat'], '.2f')}",
            _fmt_pval(gu_oos["joint_q_p_value"]),
            _status_tag("Joint Sig.", "ok")
            if (gu_oos["joint_q_p_value"] is not None and gu_oos["joint_q_p_value"] < 0.05)
            else _status_tag("Noisy / Insig.", "muted"),
        ),
        (
            "Bench. Gold→USD/AUD (AR1)",
            f"k={ga_is['max_neg_lag']} ({_fmt_num(ga_is['max_neg_corr'], '+.3f')})",
            f"k={ga_oos['max_neg_lag']} ({_fmt_num(ga_oos['max_neg_corr'], '+.3f')})",
            _fmt_pval(ga_oos["max_neg_fdr_p"]),
            _status_tag("Non-Sync k=1", "warn")
            if ga_oos["nonsync_close_warning"]["detected"]
            else _status_tag("Confirmed", "ok"),
        ),
        (
            "Granger: Gold → USD/UZS",
            f"p={_fmt_pval(gr['Gold -> USD/UZS']['in_sample']['min_p_value'])} (k={gr['Gold -> USD/UZS']['in_sample']['best_lag']})",
            f"p={_fmt_pval(gr['Gold -> USD/UZS']['out_of_sample']['min_p_value'])} (k={gr['Gold -> USD/UZS']['out_of_sample']['best_lag']})",
            _fmt_pval(gr["Gold -> USD/UZS"]["out_of_sample"]["min_fdr_p_value"]),
            _granger_status(gr["Gold -> USD/UZS"]["out_of_sample"]),
        ),
        (
            "Granger: USD/UZS → Gold",
            f"p={_fmt_pval(gr['USD/UZS -> Gold']['in_sample']['min_p_value'])} (k={gr['USD/UZS -> Gold']['in_sample']['best_lag']})",
            f"p={_fmt_pval(gr['USD/UZS -> Gold']['out_of_sample']['min_p_value'])} (k={gr['USD/UZS -> Gold']['out_of_sample']['best_lag']})",
            _fmt_pval(gr["USD/UZS -> Gold"]["out_of_sample"]["min_fdr_p_value"]),
            _granger_status(gr["USD/UZS -> Gold"]["out_of_sample"]),
        ),
        (
            "Granger: DXY → USD/UZS",
            f"p={_fmt_pval(gr['DXY -> USD/UZS']['in_sample']['min_p_value'])} (k={gr['DXY -> USD/UZS']['in_sample']['best_lag']})",
            f"p={_fmt_pval(gr['DXY -> USD/UZS']['out_of_sample']['min_p_value'])} (k={gr['DXY -> USD/UZS']['out_of_sample']['best_lag']})",
            _fmt_pval(gr["DXY -> USD/UZS"]["out_of_sample"]["min_fdr_p_value"]),
            _granger_status(gr["DXY -> USD/UZS"]["out_of_sample"]),
        ),
        (
            "Granger: Gold → USD/AUD",
            f"p={_fmt_pval(gr['Gold -> USD/AUD']['in_sample']['min_p_value'])} (k={gr['Gold -> USD/AUD']['in_sample']['best_lag']})",
            f"p={_fmt_pval(gr['Gold -> USD/AUD']['out_of_sample']['min_p_value'])} (k={gr['Gold -> USD/AUD']['out_of_sample']['best_lag']})",
            _fmt_pval(gr["Gold -> USD/AUD"]["out_of_sample"]["min_fdr_p_value"]),
            _granger_status(gr["Gold -> USD/AUD"]["out_of_sample"]),
        ),
        (
            "ADF Returns (Full: UZS | Gold | AUD)",
            f"p={_fmt_pval(adf['usd_uzs']['log_return']['p_value'])}",
            f"p={_fmt_pval(adf['gold']['log_return']['p_value'])}",
            _fmt_pval(adf["usdaud"]["log_return"]["p_value"]),
            _status_tag("Stationary", "ok"),
        ),
        (
            "HMM S0 Managed (share / ann vol)",
            hmm_split["0"]["is"],
            hmm_split["0"]["oos"],
            "—",
            _status_tag(f"Full {hmm_full['0']['share_pct']:.1f}%", "muted"),
        ),
        (
            "HMM S1 Shock-Abs (share / ann vol)",
            hmm_split["1"]["is"],
            hmm_split["1"]["oos"],
            "—",
            _status_tag(f"Full {hmm_full['1']['share_pct']:.1f}%", "warn"),
        ),
    ]

    html_rows = []
    for metric, is_v, oos_v, fdr_v, status_html in rows:
        html_rows.append(
            f"<tr>"
            f'<td class="col-metric">{html.escape(metric)}</td>'
            f'<td class="num">{html.escape(is_v)}</td>'
            f'<td class="num">{html.escape(oos_v)}</td>'
            f'<td class="num">{html.escape(fdr_v)}</td>'
            f"<td>{status_html}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


def build_dashboard(
    aligned_path: Path = ALIGNED_MACRO_PATH,
    results_path: Path = ANALYSIS_RESULTS_PATH,
    output_path: Path = DASHBOARD_HTML_PATH,
) -> Path:
    """Render pitch-black Bloomberg Terminal docs/index.html."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    aligned_df = pd.read_parquet(aligned_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))

    note = results["morning_desk_note"]
    split = results["split_metadata"]
    pw_series = results["prewhitening"]["series"]
    hmm_stats = results["hmm"]["state_stats"]
    steril = results["sterilization"]

    ccf_pw_payload = _build_ccf_payload_for_mode(
        results["ccf_modes"]["prewhitened"], "AR(1) Pre-Whitened Residuals"
    )
    ccf_raw_payload = _build_ccf_payload_for_mode(
        results["ccf_modes"]["raw"], "Raw Log Returns"
    )
    ccf_bundle_json = json.dumps(
        {"prewhitened": ccf_pw_payload, "raw": ccf_raw_payload},
        separators=(",", ":"),
    )

    overlay_fig = _build_overlay_120d_figure(aligned_df, results)
    rolling_fig = _build_rolling_figure(results)
    hmm_fig = _build_hmm_figure(aligned_df, results)

    overlay_html = overlay_fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id="chart-overlay-120d",
        config={"displayModeBar": False, "responsive": True},
    )
    rolling_html = rolling_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="chart-rolling",
        config={"displayModeBar": False, "responsive": True},
    )
    hmm_html = hmm_fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="chart-hmm",
        config={"displayModeBar": False, "responsive": True},
    )

    t_pw = ccf_pw_payload["telemetry"]
    prob_disp = note.get("current_high_vol_prob_display") or _fmt_prob_pct(
        note.get("current_high_vol_prob")
    )
    phi_uzs = _fmt_num(pw_series["ret_usd_uzs"]["phi"], "+.3f")
    phi_gold = _fmt_num(pw_series["ret_gold"]["phi"], "+.3f")
    phi_aud = _fmt_num(pw_series["ret_usdaud"]["phi"], "+.3f")
    gold_beta_str = _fmt_num(note["latest_60d_gold_beta"], "+.4f")
    gold_corr_str = _fmt_num(note["latest_60d_gold_corr"], "+.3f")
    dxy_beta_str = _fmt_num(note["latest_60d_dxy_beta"], "+.4f")
    regime_cls = "accent-cyan" if note["current_regime_id"] == 0 else "accent-amber"
    status_cls = "tag-ok" if "Confirmed" in t_pw["oos_status"] else "tag-muted"

    diag_rows = _build_diagnostics_rows_html(results)

    if t_pw["nonsync"]:
        initial_warn_cls = "warn-strip"
        initial_warn_html = (
            f'<span class="warn-key">NON-SYNC CLOSE ARTIFACT</span> '
            f'{html.escape(t_pw["nonsync_msg"])}'
        )
    else:
        initial_warn_cls = "warn-strip warn-strip-muted"
        initial_warn_html = (
            '<span class="warn-key-muted">SYNC CHECK</span> '
            "No sharp k=1 non-synchronous close artifact detected for Gold→USD/AUD in this mode."
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>UZS EM FX &amp; Commodities Lead-Lag Monitor</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --canvas: {CANVAS_BG};
      --surface: {SURFACE_BG};
      --row-alt: {ROW_ALT_BG};
      --border: {BORDER};
      --border-strong: {BORDER_STRONG};
      --ink: {TEXT_PRIMARY};
      --muted: {TEXT_MUTED};
      --amber: {AMBER};
      --cyan: {CYAN};
      --green: {GREEN};
      --red: {RED};
      --sans: {SANS_FONT};
      --mono: {MONO_FONT};
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--canvas);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 12px;
      line-height: 1.35;
      -webkit-font-smoothing: antialiased;
    }}
    .shell {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 12px 16px 20px 16px;
    }}
    .num {{
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }}

    /* Row 1: Compact Masthead */
    .masthead {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 0 0 8px 0;
      border-bottom: 1px solid var(--border);
      margin-bottom: 8px;
    }}
    .masthead-left {{
      display: flex;
      align-items: baseline;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .title {{
      font-size: 14px;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--amber);
    }}
    .subtitle-tag {{
      font-size: 10px;
      letter-spacing: 0.10em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .masthead-right {{
      display: flex;
      align-items: center;
      gap: 14px;
      font-size: 10px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      flex-wrap: wrap;
    }}
    .rule-pill {{
      color: var(--cyan);
      font-weight: 600;
      border: 1px solid var(--border);
      padding: 2px 6px;
      background: var(--surface);
    }}

    /* Row 2: Flat Horizontal Telemetry Ticker Strip */
    .ticker-strip {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      background: var(--surface);
      border: 1px solid var(--border);
      margin-bottom: 8px;
    }}
    .ticker-cell {{
      padding: 9px 12px;
      border-right: 1px solid var(--border);
      min-width: 0;
    }}
    .ticker-cell:last-child {{
      border-right: none;
    }}
    .micro-label {{
      font-size: 10px;
      letter-spacing: 0.10em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 3px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .ticker-val {{
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 16px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.2;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .ticker-sub {{
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 10.5px;
      color: var(--muted);
      margin-top: 3px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .accent-cyan {{ color: var(--cyan); }}
    .accent-amber {{ color: var(--amber); }}
    .accent-green {{ color: var(--green); }}
    .accent-red {{ color: var(--red); }}

    /* Flat Panel Surface */
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 10px 12px;
      margin-bottom: 8px;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 6px;
      flex-wrap: wrap;
    }}
    .panel-title {{
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink);
    }}
    .panel-sub {{
      font-size: 10.5px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .toggle-group {{
      display: inline-flex;
      border: 1px solid var(--border);
      background: var(--canvas);
    }}
    .toggle-btn {{
      appearance: none;
      border: none;
      background: transparent;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 10px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 4px 8px;
      cursor: pointer;
      border-radius: 0;
    }}
    .toggle-btn + .toggle-btn {{
      border-left: 1px solid var(--border);
    }}
    .toggle-btn.active {{
      background: var(--amber);
      color: #000000;
      font-weight: 600;
    }}
    .warn-strip {{
      margin-top: 4px;
      padding: 4px 8px;
      border-left: 2px solid var(--amber);
      background: rgba(255, 153, 0, 0.07);
      font-family: var(--mono);
      font-size: 10px;
      color: #E0B268;
    }}
    .warn-strip-muted {{
      border-left-color: var(--border-strong);
      background: transparent;
      color: var(--muted);
    }}
    .warn-key {{
      color: var(--amber);
      font-weight: 600;
      margin-right: 6px;
    }}
    .warn-key-muted {{
      color: var(--muted);
      font-weight: 600;
      margin-right: 6px;
    }}

    /* Bottom Evidence Row (55% / 45%) */
    .evidence-grid {{
      display: grid;
      grid-template-columns: 55% 1fr;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .evidence-grid .panel {{
      margin-bottom: 0;
    }}
    .regime-bar {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding-top: 6px;
      margin-top: 4px;
      border-top: 1px solid var(--border);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 10px;
      color: var(--muted);
      flex-wrap: wrap;
    }}

    /* Drill-Down Row */
    .drill-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-bottom: 8px;
    }}
    .drill-grid .panel {{
      margin-bottom: 0;
    }}

    /* Dense Hairline Table */
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 11px;
    }}
    th, td {{
      padding: 5.5px 6px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      font-size: 9.5px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      border-bottom: 1px solid var(--border-strong);
    }}
    tbody tr:nth-child(even) {{
      background: var(--row-alt);
    }}
    tbody tr:last-child td {{
      border-bottom: none;
    }}
    .col-metric {{
      color: var(--ink);
      font-family: var(--sans);
      white-space: normal;
    }}
    .tag {{
      display: inline-block;
      padding: 1px 5px;
      font-family: var(--mono);
      font-size: 9.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      border: 1px solid var(--border);
    }}
    .tag-ok {{
      color: var(--green);
      border-color: rgba(0, 200, 5, 0.45);
      background: rgba(0, 200, 5, 0.08);
    }}
    .tag-warn {{
      color: var(--amber);
      border-color: rgba(255, 153, 0, 0.45);
      background: rgba(255, 153, 0, 0.08);
    }}
    .tag-err {{
      color: var(--red);
      border-color: rgba(255, 59, 48, 0.45);
      background: rgba(255, 59, 48, 0.08);
    }}
    .tag-muted {{
      color: var(--muted);
      border-color: var(--border);
      background: transparent;
    }}

    footer {{
      border-top: 1px solid var(--border);
      padding-top: 8px;
      font-family: var(--mono);
      font-size: 10px;
      color: var(--muted);
      line-height: 1.5;
    }}
    footer strong {{
      color: var(--ink);
      font-weight: 500;
    }}

    @media (max-width: 1120px) {{
      .ticker-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .ticker-cell {{ border-bottom: 1px solid var(--border); }}
      .evidence-grid, .drill-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <!-- Compact Masthead -->
    <header class="masthead">
      <div class="masthead-left">
        <span class="title">UZS EM FX &amp; Commodities Lead-Lag Monitor</span>
        <span class="subtitle-tag">CBU Principle of Neutrality • Terminal View</span>
      </div>
      <div class="masthead-right">
        <span class="rule-pill">QUOTE RULE: ↑ = WEAKER LOCAL FX VS. USD</span>
        <span class="num">FIXING {html.escape(note["latest_date"])}</span>
        <span class="num">SPLIT {html.escape(split["split_date"])} (70/30)</span>
        <span class="num">RUN {html.escape(note["last_run_utc"])}</span>
      </div>
    </header>

    <!-- Flat Horizontal Telemetry Ticker Strip -->
    <section class="ticker-strip" aria-label="Desk Telemetry">
      <div class="ticker-cell">
        <div class="micro-label">Current Regime (20d HMM)</div>
        <div class="ticker-val {regime_cls}">{html.escape(note["current_regime"])}</div>
        <div class="ticker-sub">P(HIGH-VOL): {html.escape(prob_disp)} · SPOT {note["latest_usd_uzs"]:,.2f}</div>
      </div>
      <div class="ticker-cell">
        <div class="micro-label">60d Gold Beta</div>
        <div class="ticker-val">{gold_beta_str}</div>
        <div class="ticker-sub">GOLD r={gold_corr_str} · DXY β={dxy_beta_str}</div>
      </div>
      <div class="ticker-cell">
        <div class="micro-label">Gold→UZS OOS Breaches</div>
        <div class="ticker-val" id="tel-breaches" style="font-size:13.5px;">k={t_pw["oos_pos_k"]} ({t_pw["oos_pos_r"]}) / k={t_pw["oos_neg_k"]} ({t_pw["oos_neg_r"]})</div>
        <div class="ticker-sub" id="tel-breaches-sub">POS q={t_pw["oos_pos_q"]} · NEG q={t_pw["oos_neg_q"]}</div>
      </div>
      <div class="ticker-cell">
        <div class="micro-label">BH-FDR &amp; Joint Q(1–20)</div>
        <div class="ticker-val" id="tel-fdr">min q={t_pw["oos_min_q"]}</div>
        <div class="ticker-sub" id="tel-fdr-sub">Q p={t_pw["oos_q_p"]} · <span class="tag {status_cls}" id="tel-status">{html.escape(t_pw["oos_status"])}</span></div>
      </div>
      <div class="ticker-cell">
        <div class="micro-label">Bench. Gold→USD/AUD (OOS)</div>
        <div class="ticker-val" id="tel-bench">k={t_pw["bench_k"]} ({t_pw["bench_r"]})</div>
        <div class="ticker-sub" id="tel-bench-sub">FDR q={t_pw["bench_q"]} · {"NON-SYNC k=1 ARTIFACT" if t_pw["nonsync"] else "SYNC OK"}</div>
      </div>
    </section>

    <!-- Primary CCF Profile Panel -->
    <section class="panel">
      <div class="panel-head">
        <div>
          <div class="panel-title">Cross-Correlation Profile · Gold → USD/UZS vs. Quote-Aligned USD/AUD</div>
          <div class="panel-sub">
            Direction rule: <strong style="color:var(--ink);">↑ = weaker local FX vs. USD</strong> &nbsp;|&nbsp;
            <span class="num">IS AR(1) φ(UZS)={phi_uzs}, φ(Gold)={phi_gold}, φ(USD/AUD)={phi_aud}</span> &nbsp;|&nbsp;
            <span id="ccf-mode-label">Mode: AR(1) Pre-Whitened Residuals</span> &nbsp;|&nbsp;
            Hollow dot = raw Bartlett breach · Solid diamond = BH-FDR &lt; 5%
          </div>
        </div>
        <div class="toggle-group" role="tablist" aria-label="CCF Mode Toggle">
          <button type="button" class="toggle-btn active" id="btn-pw" data-mode="prewhitened">AR(1) Pre-Whitened</button>
          <button type="button" class="toggle-btn" id="btn-raw" data-mode="raw">Raw Returns</button>
        </div>
      </div>
      <div id="chart-ccf"></div>
      <div class="{initial_warn_cls}" id="ccf-warn-strip">{initial_warn_html}</div>
    </section>

    <!-- Bottom Context Panel: Two-Column Desk Evidence Row -->
    <section class="evidence-grid">
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">USD/UZS Spot vs. Gold Overlay (Normalized = 100, Trailing 120d)</div>
            <div class="panel-sub">Shaded amber intervals denote HMM State 1 (Shock-Absorbing / High-Vol)</div>
          </div>
          <span class="tag tag-muted">BASE = 100</span>
        </div>
        {overlay_html}
        <div class="regime-bar">
          <span>S0 MANAGED: {hmm_stats["0"]["share_pct"]:.1f}% ({hmm_stats["0"]["count_days"]}d) · {hmm_stats["0"]["annualized_vol_pct"]:.2f}% ANN VOL</span>
          <span style="color:var(--amber);">S1 SHOCK-ABS: {hmm_stats["1"]["share_pct"]:.1f}% ({hmm_stats["1"]["count_days"]}d) · {hmm_stats["1"]["annualized_vol_pct"]:.2f}% ANN VOL</span>
          <span>AR(1) φ(UZS)={phi_uzs}</span>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Summary Diagnostics</div>
            <div class="panel-sub">IS ({split["is_n"]}d) vs. OOS ({split["oos_n"]}d) • Benjamini-Hochberg FDR across tested lags</div>
          </div>
          <span class="tag tag-muted">ZERO LOOK-AHEAD</span>
        </div>
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              <th>IS Value</th>
              <th>OOS Value</th>
              <th>FDR p-val</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {diag_rows}
          </tbody>
        </table>
      </div>
    </section>

    <!-- Secondary Analytical Drill-Down -->
    <section class="drill-grid">
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">Rolling 60d Beta &amp; Correlation vs. USD/UZS</div>
            <div class="panel-sub">Gold (Amber) &amp; DXY (Cyan) • Dashed amber line marks IS/OOS chronological split</div>
          </div>
        </div>
        {rolling_html}
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">USD/UZS Full-History Spot &amp; 2-State HMM Regime Timeline</div>
            <div class="panel-sub">Model fitted strictly on IS standardized 20d realized vol &amp; mean |return|</div>
          </div>
        </div>
        {hmm_html}
      </div>
    </section>

    <footer>
      <strong>ALIGNMENT &amp; BIAS GUARD:</strong> Global closes (UTC) are forward-filled up to 3 trading days across holidays and strictly lagged by 1 trading day (<code>global_source_date &lt; cbu_date</code>) relative to Tashkent (UTC+5) CBU fixings.
      <strong>PRE-WHITENING &amp; FDR:</strong> Univariate OLS AR(1) fitted strictly on In-Sample (Haugh 1976) removes serial persistence prior to CCF; two-sided Student-t p-values are adjusted via Benjamini-Hochberg FDR across 21 lags (k=0..20) alongside joint Haugh-Box Q(1–20).
      <strong>STERILIZATION PROXY ({html.escape(steril["status"].upper())}):</strong> {html.escape(steril["formula"])} — {html.escape(steril["note"])}
    </footer>
  </div>

  <script>
    const CCF_BUNDLE = {ccf_bundle_json};
    const PLOT_CFG = {{ displayModeBar: false, responsive: true }};

    function escapeHtml(str) {{
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function renderCCF(mode) {{
      const payload = CCF_BUNDLE[mode];
      Plotly.react("chart-ccf", payload.traces, payload.layout, PLOT_CFG);

      const t = payload.telemetry;
      document.getElementById("ccf-mode-label").textContent = "Mode: " + payload.mode_label;
      document.getElementById("tel-breaches").textContent =
        "k=" + t.oos_pos_k + " (" + t.oos_pos_r + ") / k=" + t.oos_neg_k + " (" + t.oos_neg_r + ")";
      document.getElementById("tel-breaches-sub").textContent =
        "POS q=" + t.oos_pos_q + " · NEG q=" + t.oos_neg_q;
      document.getElementById("tel-fdr").textContent = "min q=" + t.oos_min_q;
      const statusCls = t.oos_status.indexOf("Confirmed") >= 0 ? "tag-ok" : "tag-muted";
      document.getElementById("tel-fdr-sub").innerHTML =
        'Q p=' + t.oos_q_p + ' · <span class="tag ' + statusCls + '" id="tel-status">' + escapeHtml(t.oos_status) + '</span>';
      document.getElementById("tel-bench").textContent = "k=" + t.bench_k + " (" + t.bench_r + ")";
      document.getElementById("tel-bench-sub").textContent =
        "FDR q=" + t.bench_q + " · " + (t.nonsync ? "NON-SYNC k=1 ARTIFACT" : "SYNC OK");

      const warnEl = document.getElementById("ccf-warn-strip");
      if (t.nonsync) {{
        warnEl.className = "warn-strip";
        warnEl.innerHTML =
          '<span class="warn-key">NON-SYNC CLOSE ARTIFACT</span> ' + escapeHtml(t.nonsync_msg);
      }} else {{
        warnEl.className = "warn-strip warn-strip-muted";
        warnEl.innerHTML =
          '<span class="warn-key-muted">SYNC CHECK</span> No sharp k=1 non-synchronous close artifact detected for Gold→USD/AUD in this mode.';
      }}

      document.getElementById("btn-pw").classList.toggle("active", mode === "prewhitened");
      document.getElementById("btn-raw").classList.toggle("active", mode === "raw");
    }}

    document.getElementById("btn-pw").addEventListener("click", () => renderCCF("prewhitened"));
    document.getElementById("btn-raw").addEventListener("click", () => renderCCF("raw"));
    renderCCF("prewhitened");
  </script>
</body>
</html>
"""
    output_path.write_text(page, encoding="utf-8")
    LOGGER.info("Built Bloomberg Terminal dashboard at %s (%d bytes)", output_path, len(page.encode("utf-8")))
    return output_path


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    out = build_dashboard()
    print(f"Dashboard built: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
