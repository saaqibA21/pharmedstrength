"""Interactive Plotly chart builders for pharmaceutical stability monitoring and AI forecasting."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backend.schemas import TEST_PARAMETERS

BATCH_PALETTE = [
    "#0F766E",  # deep teal
    "#1D4ED8",  # royal blue
    "#7C3AED",  # violet
    "#0369A1",  # cyan-blue
    "#0D9488",  # teal
    "#4F46E5",  # indigo
    "#2563EB",  # blue
    "#059669",  # emerald
]


def _base_layout(title: str, y_title: str, height: int = 390) -> dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(size=15, color="#0F172A"), x=0.01),
        xaxis=dict(
            title=dict(text="Storage Time (Months)", font=dict(color="#1E293B", size=12)),
            tickfont=dict(color="#334155", size=11),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
            dtick=3,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#1E293B", size=12)),
            tickfont=dict(color="#334155", size=11),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
        ),
        height=height + 36,
        margin=dict(l=55, r=24, t=46, b=96),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#1E293B"),
        ),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B"),
    )


def build_trend_chart(
    df: pd.DataFrame,
    test_name: str,
    spec: Optional[dict[str, Any]],
    storage_condition_label: str,
    height: int = 370,
) -> go.Figure:
    """Build an interactive Plotly line chart with product-specific spec limits, OOS, and OOT markers."""
    meta = TEST_PARAMETERS[test_name]
    col = meta["column"]
    unit = spec["unit"] if spec else meta["unit"]
    fig = go.Figure()

    if df.empty or col not in df.columns or df[col].dropna().empty:
        fig.update_layout(**_base_layout(f"{test_name} vs Time — No Data", f"{test_name} ({unit})", height))
        fig.add_annotation(
            text="No measurements available for the selected filters.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#64748B", size=13),
        )
        return fig

    lower = spec["lower_limit"] if spec else None
    upper = spec["upper_limit"] if spec else None

    # Determine x-span for limit bands
    x_min = max(0.0, float(df["time_point_month"].min()) - 0.5)
    x_max = float(df["time_point_month"].max()) + 1.0

    # Shaded acceptable specification band when both limits exist
    if lower is not None and upper is not None:
        fig.add_hrect(
            y0=lower,
            y1=upper,
            fillcolor="rgba(16, 185, 129, 0.08)",
            line_width=0,
            layer="below",
        )

    # Plot each batch (+ condition if 'All' selected)
    multi_cond = df["storage_condition"].nunique() > 1
    groups = list(df.groupby(["batch_id", "storage_condition"], sort=True))

    for i, ((bid, cond), g) in enumerate(groups):
        g = g.sort_values("time_point_month").dropna(subset=[col])
        if g.empty:
            continue
        color = BATCH_PALETTE[i % len(BATCH_PALETTE)]
        dash = "solid" if "30" in cond else "dash"
        label = f"{bid} ({cond})" if multi_cond else bid

        hover_text = []
        for _, r in g.iterrows():
            st = r.get(f"{col}_status", "PASS")
            oot_txt = "<br><b>OOT Flag</b>" if r.get(f"{col}_oot", False) else ""
            hover_text.append(
                f"<b>{bid}</b> | {cond}<br>"
                f"Month: {r['time_point_month']:g}<br>"
                f"{test_name}: <b>{r[col]:.2f} {unit}</b><br>"
                f"Status: {st}{oot_txt}"
            )

        fig.add_trace(
            go.Scatter(
                x=g["time_point_month"],
                y=g[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.2, dash=dash),
                marker=dict(size=7, color=color),
                hovertext=hover_text,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    # Overlay OOT (Out-of-Trend) markers in amber diamonds
    if f"{col}_oot" in df.columns:
        oot_df = df[df[f"{col}_oot"] == True].dropna(subset=[col])  # noqa: E712
        if not oot_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=oot_df["time_point_month"],
                    y=oot_df[col],
                    mode="markers",
                    name="Out-of-Trend (OOT)",
                    marker=dict(
                        symbol="diamond-open",
                        size=14,
                        color="#D97706",
                        line=dict(width=2.6, color="#D97706"),
                    ),
                    hovertext=[
                        f"<b>OOT — {r['batch_id']}</b> (M{r['time_point_month']:g})<br>"
                        f"{test_name}: {r[col]:.2f} {unit}<br>{r.get('oot_details', '')}"
                        for _, r in oot_df.iterrows()
                    ],
                    hovertemplate="%{hovertext}<extra></extra>",
                )
            )

    # Overlay OOS (FAIL) markers in red X
    if f"{col}_status" in df.columns:
        oos_df = df[df[f"{col}_status"] == "FAIL"].dropna(subset=[col])
        if not oos_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=oos_df["time_point_month"],
                    y=oos_df[col],
                    mode="markers",
                    name="Out-of-Spec (FAIL)",
                    marker=dict(
                        symbol="x",
                        size=13,
                        color="#DC2626",
                        line=dict(width=2.5, color="#DC2626"),
                    ),
                    hovertext=[
                        f"<b>FAIL (OOS) — {r['batch_id']}</b> (M{r['time_point_month']:g})<br>"
                        f"{test_name}: {r[col]:.2f} {unit}<br>{r.get('oos_details', '')}"
                        for _, r in oos_df.iterrows()
                    ],
                    hovertemplate="%{hovertext}<extra></extra>",
                )
            )

    # Product-specific horizontal spec lines
    if lower is not None and not (test_name in ("Friability", "Disintegration", "Impurities") and lower == 0.0):
        fig.add_trace(
            go.Scatter(
                x=[x_min, x_max],
                y=[lower, lower],
                mode="lines",
                name=f"LSL ({lower:g} {unit})",
                line=dict(color="#DC2626", width=1.8, dash="dot"),
                hoverinfo="skip",
            )
        )
    if upper is not None and not (test_name == "Dissolution" and upper == 100.0):
        fig.add_trace(
            go.Scatter(
                x=[x_min, x_max],
                y=[upper, upper],
                mode="lines",
                name=f"USL ({upper:g} {unit})",
                line=dict(color="#B91C1C", width=1.8, dash="dashdot"),
                hoverinfo="skip",
            )
        )

    # Sensible y-range padding so limit lines are always visible
    y_vals = list(df[col].dropna().astype(float).values)
    if lower is not None and not (test_name in ("Friability", "Disintegration", "Impurities") and lower == 0.0):
        y_vals.append(float(lower))
    if upper is not None and not (test_name == "Dissolution" and upper == 100.0):
        y_vals.append(float(upper))
    y_lo, y_hi = min(y_vals), max(y_vals)
    pad = max((y_hi - y_lo) * 0.14, 0.25 if test_name not in ("Friability", "Impurities") else 0.08)

    layout = _base_layout(
        f"{test_name} vs Time ({storage_condition_label})",
        f"{test_name} ({unit})",
        height=height,
    )
    layout["yaxis"]["range"] = [y_lo - pad, y_hi + pad]
    fig.update_layout(**layout)
    return fig


def build_forecast_chart(
    fc: dict[str, Any],
    labeled_shelf_life: int,
    storage_condition: str,
    input_label: str,
    hist_df: Optional[pd.DataFrame] = None,
    height: int = 430,
) -> go.Figure:
    """Build interactive AI prediction fan chart with 95% confidence band & spec crossing."""
    test_name = fc["test_name"]
    col = fc["column"]
    unit = fc["unit"]
    fig = go.Figure()

    months = fc["curve"]["months"]
    mean = fc["curve"]["mean"]
    lo95 = fc["curve"]["lower_95"]
    hi95 = fc["curve"]["upper_95"]

    # Historical batches scatter (subtle grey context)
    if hist_df is not None and not hist_df.empty and col in hist_df.columns:
        sub_h = hist_df.dropna(subset=[col])
        if not sub_h.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub_h["time_point_month"],
                    y=sub_h[col],
                    mode="markers",
                    name="Historical Batches (Training)",
                    marker=dict(size=6, color="rgba(100, 116, 139, 0.45)", symbol="circle"),
                    hovertemplate=(
                        "Historical batch point<br>Month: %{x}<br>"
                        f"{test_name}: %{{y:.2f}} {unit}<extra></extra>"
                    ),
                )
            )

    # 95% Confidence / Prediction band
    fig.add_trace(
        go.Scatter(
            x=months + months[::-1],
            y=hi95 + lo95[::-1],
            fill="toself",
            fillcolor="rgba(15, 118, 110, 0.14)",
            line=dict(color="rgba(15, 118, 110, 0)"),
            hoverinfo="skip",
            showlegend=True,
            name="95% Prediction Band",
        )
    )

    # Predicted mean curve
    fig.add_trace(
        go.Scatter(
            x=months,
            y=mean,
            mode="lines",
            name="Predicted Trend (Mean)",
            line=dict(color="#0F766E", width=3.0),
            hovertemplate=(
                f"<b>Month %{{x:g}}</b><br>Predicted {test_name}: %{{y:.2f}} {unit}<extra></extra>"
            ),
        )
    )

    # Lower 95% dashed line (for higher-better params) or Upper 95% (for lower-better)
    if fc["direction"] == "higher_better":
        fig.add_trace(
            go.Scatter(
                x=months,
                y=lo95,
                mode="lines",
                name="Conservative 95% LCB",
                line=dict(color="#0D9488", width=1.4, dash="dot"),
                hovertemplate=(
                    f"Month %{{x:g}}<br>95% Lower Bound: %{{y:.2f}} {unit}<extra></extra>"
                ),
            )
        )
    elif fc["direction"] == "lower_better":
        fig.add_trace(
            go.Scatter(
                x=months,
                y=hi95,
                mode="lines",
                name="Conservative 95% UCB",
                line=dict(color="#0D9488", width=1.4, dash="dot"),
                hovertemplate=(
                    f"Month %{{x:g}}<br>95% Upper Bound: %{{y:.2f}} {unit}<extra></extra>"
                ),
            )
        )

    # Actual observed points for the target batch / manual input
    obs_m = fc["observed"]["months"]
    obs_v = fc["observed"]["values"]
    if obs_m:
        fig.add_trace(
            go.Scatter(
                x=obs_m,
                y=obs_v,
                mode="markers+lines",
                name=f"Observed ({input_label})",
                line=dict(color="#1D4ED8", width=2.2),
                marker=dict(size=10, color="#1D4ED8", line=dict(width=1.5, color="#FFFFFF")),
                hovertemplate=(
                    f"<b>Observed — {input_label}</b><br>Month: %{{x:g}}<br>"
                    f"{test_name}: %{{y:.2f}} {unit}<extra></extra>"
                ),
            )
        )

    # Highlight requested horizon prediction points
    hp = fc["horizon_predictions"]
    if hp:
        h_colors = [
            "#15803D" if p["status"] == "PASS" else ("#D97706" if p["status"] == "AT RISK" else "#DC2626")
            for p in hp
        ]
        fig.add_trace(
            go.Scatter(
                x=[p["month"] for p in hp],
                y=[p["predicted"] for p in hp],
                mode="markers",
                name="Forecast Checkpoints",
                marker=dict(
                    size=11,
                    color=h_colors,
                    symbol="diamond",
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                hovertext=[
                    f"<b>Forecast Month {p['month']}</b><br>"
                    f"Predicted: <b>{p['predicted']:.2f} {unit}</b><br>"
                    f"95% CI: [{p['lower_95']:.2f}, {p['upper_95']:.2f}]<br>"
                    f"Status: <b>{p['status']}</b>"
                    for p in hp
                ],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    # Product-specific spec limit line
    lower = fc.get("lower_limit")
    upper = fc.get("upper_limit")
    if lower is not None and not (test_name in ("Friability", "Disintegration", "Impurities") and lower == 0.0):
        fig.add_trace(
            go.Scatter(
                x=[min(months), max(months)],
                y=[lower, lower],
                mode="lines",
                name=f"Spec LSL ({lower:g} {unit})",
                line=dict(color="#DC2626", width=2.0, dash="dash"),
                hoverinfo="skip",
            )
        )
    if upper is not None and not (test_name == "Dissolution" and upper == 100.0):
        fig.add_trace(
            go.Scatter(
                x=[min(months), max(months)],
                y=[upper, upper],
                mode="lines",
                name=f"Spec USL ({upper:g} {unit})",
                line=dict(color="#B91C1C", width=2.0, dash="dashdot"),
                hoverinfo="skip",
            )
        )

    # Labeled shelf life vertical marker
    fig.add_vline(
        x=labeled_shelf_life,
        line_width=1.6,
        line_dash="dot",
        line_color="#475569",
        annotation_text=f"Labeled Shelf Life ({labeled_shelf_life}m)",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#334155"),
    )

    # Mark conservative crossing if within chart domain
    cons_cross = fc.get("conservative_95_crossing_month")
    if cons_cross is not None and cons_cross <= max(months):
        limit_y = lower if fc["direction"] in ("higher_better", "range") and lower is not None else upper
        if limit_y is not None:
            fig.add_annotation(
                x=cons_cross,
                y=limit_y,
                text=f"95% Bound crosses @ M{cons_cross:.0f}",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#B45309",
                font=dict(color="#92400E", size=11),
                bgcolor="#FEF3C7",
                bordercolor="#F59E0B",
                borderwidth=1,
            )

    # Clean y-axis range
    y_all = list(lo95) + list(hi95) + list(obs_v)
    if lower is not None and not (test_name in ("Friability", "Disintegration", "Impurities") and lower == 0.0):
        y_all.append(float(lower))
    if upper is not None and not (test_name == "Dissolution" and upper == 100.0):
        y_all.append(float(upper))
    y_lo, y_hi = min(y_all), max(y_all)
    pad = max((y_hi - y_lo) * 0.12, 0.3 if test_name not in ("Friability", "Impurities") else 0.08)

    layout = _base_layout(
        f"AI {test_name} Forecast — {input_label} ({storage_condition})",
        f"{test_name} ({unit})",
        height=height,
    )
    layout["xaxis"]["dtick"] = 6
    layout["yaxis"]["range"] = [y_lo - pad, y_hi + pad]
    fig.update_layout(**layout)
    return fig
