"""PharmaStability AI — Interactive Pharmaceutical Stability Dashboard & Predictor.

B.Pharm Final-Year Project:
- Product Master & Product-Specific Specification Master (no universal limits!)
- Batch Master & CSV/Excel Stability Upload Pipeline
- Automatic OOS (Out-of-Spec) & OOT (Out-of-Trend) Validation
- Interactive Plotly Trend Charts
- Per-Product AI Stability Effectiveness Predictor (6–12m -> 18/24/30/36m)
  with 95% Prediction Band, Risk Score, and Root-Cause / Preventive Guide

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from sqlalchemy import select

from backend.database import SessionLocal, init_db
from backend.ml_engine import (
    _load_product_condition_df,
    batch_risk_matrix,
    predict_stability,
)
from backend.models import Batch, Product, Specification, StabilityResult
from backend.schemas import DEFAULT_STORAGE_CONDITIONS, TEST_PARAMETERS
from backend.seed import seed_database
from backend.upload_service import (
    build_template_bytes,
    ingest_dataframe,
    parse_uploaded_file,
    preview_validation,
)
from backend.validation import (
    get_product_spec_map,
    get_system_overview,
    load_validated_dataframe,
)
from frontend_charts import build_forecast_chart, build_trend_chart


# ------------------------------------------------------------------
# App setup & database initialization
# ------------------------------------------------------------------
st.set_page_config(
    page_title="PharmaStability AI — Medicine Effectiveness Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
with SessionLocal() as _db:
    seed_database(_db, force=False)
    try:
        from import_and_train_real_data import ensure_literature_data

        ensure_literature_data(_db)
    except Exception:
        pass


# ------------------------------------------------------------------
# Clean pharmaceutical QA/QC styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F766E 0%, #0E4F6E 100%);
        color: #FFFFFF;
        padding: 1.15rem 1.5rem;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    .hero-banner h1 {
        font-size: 1.5rem;
        margin: 0 0 0.25rem 0;
        color: #FFFFFF;
        font-weight: 700;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.92rem;
        color: #E0F2F1;
    }
    .spec-line {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 4px;
        padding: 0.55rem 0.9rem;
        font-size: 0.85rem;
        color: #1E293B;
        margin-bottom: 0.9rem;
    }
    .spec-item {
        font-weight: 600;
        color: #0F172A;
    }
    .spec-sep {
        color: #94A3B8;
        margin: 0 0.55rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 0.85rem 1rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-val {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.1rem;
    }
    .risk-text-low { color: #16A34A; font-weight: 700; }
    .risk-text-medium { color: #D97706; font-weight: 700; }
    .risk-text-high { color: #DC2626; font-weight: 700; }
    .explain-card {
        background: #F8FAFC;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0F766E;
        border-radius: 4px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .explain-card h4 {
        color: #0F172A;
        margin: 0 0 0.5rem 0;
        font-size: 1rem;
        font-weight: 700;
    }
    .explain-card ul {
        color: #1E293B;
        margin: 0;
        padding-left: 1.2rem;
    }
    .explain-card li {
        color: #1E293B;
        margin-bottom: 0.45rem;
        line-height: 1.45;
        font-size: 0.9rem;
    }
    .explain-card strong {
        color: #0F172A;
    }
    .explain-why {
        border-left-color: #D97706;
        background: #FFFBEB;
    }
    .explain-prevent {
        border-left-color: #1D4ED8;
        background: #EFF6FF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_spec_limit(spec: dict) -> str:
    lo = spec["lower_limit"]
    hi = spec["upper_limit"]
    u = spec["unit"]
    if lo is not None and hi is not None:
        if lo == 0.0:
            return f"≤ {hi:g} {u}"
        if u == "%" and hi == 100.0:
            return f"≥ {lo:g}{u}"
        return f"{lo:g}–{hi:g} {u}"
    if lo is not None:
        return f"≥ {lo:g} {u}"
    if hi is not None:
        return f"≤ {hi:g} {u}"
    return "Not set"


def _render_kpi(label: str, value: str, sub: str = "", value_color: str = "#0F172A") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-val" style="color:{value_color};">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_markdown_report(res: dict) -> str:
    lines = [
        f"# PharmaStability AI — Prediction Report",
        f"**Product:** {res['product_name']} (`{res['product_id']}`)",
        f"**Target Input:** {res['input_label']}",
        f"**Storage Condition:** {res['storage_condition']}",
        f"**Labeled Shelf Life:** {res['labeled_shelf_life_months']} months",
        f"**Risk Assessment:** **{res['risk_level']}** (Score: {res['risk_score']}/100)",
        "",
        "## Shelf-Life Estimate",
        f"- Mean Trend Crossing: {res['estimated_shelf_life_mean_months'] or 'Beyond horizon'} months",
        f"- Conservative 95% Bound Crossing: {res['estimated_shelf_life_95_months'] or 'Beyond horizon'} months",
        f"- Remaining Shelf Life (95% conservative): {res['remaining_shelf_life_95_months'] or 'Within horizon'} months",
        "",
        "## Key Parameter Forecasts",
        "| Parameter | Month | Predicted | 95% CI | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for pname in ("Assay", "Dissolution", "Impurities", "Hardness", "Friability", "Disintegration"):
        fc = res["forecasts"].get(pname, {})
        if not fc.get("available"):
            continue
        for h in fc["horizon_predictions"]:
            lines.append(
                f"| {pname} ({fc['unit']}) | {h['month']} | {h['predicted']:.2f} | "
                f"[{h['lower_95']:.2f}, {h['upper_95']:.2f}] | {h['status']} |"
            )
    exp = res["explanation"]
    lines.extend(
        [
            "",
            "## How It Happened",
            *[f"- {p}" for p in exp["how_it_happened"]],
            "",
            "## Why It Happened",
            *[f"- {p}" for p in exp["why_it_happened"]],
            "",
            "## How to Prevent It (CAPA Recommendations)",
            *[f"- {p}" for p in exp["how_to_prevent"]],
            "",
            "_Disclaimer: Generated for educational/B.Pharm project demonstration, not a validated commercial GMP release decision._",
        ]
    )
    return "\n".join(lines)


# ------------------------------------------------------------------
# Sidebar Navigation & Global Product / Batch / Condition Filters
# ------------------------------------------------------------------
with SessionLocal() as db:
    products = db.scalars(select(Product).order_by(Product.product_id)).all()
    product_options = {p.product_id: f"{p.product_name} {p.strength} [{p.product_id}]" for p in products}
    sys_overview = get_system_overview(db)

with st.sidebar:
    st.markdown("## PharmaStability AI")
    st.caption("Tablet Stability Monitoring & Shelf-Life Predictor (v1.0)")
    page = st.radio(
        "Workspace",
        [
            "Overview & Alerts",
            "Trend Charts & Validation",
            "AI Effectiveness Predictor",
            "Upload Stability Data",
            "Product & Batch Master",
        ],
        index=2,
    )
    st.divider()

    if product_options:
        selected_product_id = st.selectbox(
            "Select Product",
            options=list(product_options.keys()),
            format_func=lambda pid: product_options[pid],
        )
        with SessionLocal() as db:
            active_product = db.get(Product, selected_product_id)
            active_specs = get_product_spec_map(db, selected_product_id)
            prod_batches = db.scalars(
                select(Batch)
                .where(Batch.product_id == selected_product_id)
                .order_by(Batch.batch_id)
            ).all()
            batch_ids_all = [b.batch_id for b in prod_batches]
            cond_choices = list(
                dict.fromkeys(
                    [
                        active_product.long_term_condition,
                        active_product.accelerated_condition,
                    ]
                    + DEFAULT_STORAGE_CONDITIONS
                )
            )
        selected_batches = st.multiselect(
            "Filter Batch(es)",
            options=batch_ids_all,
            default=batch_ids_all,
            help="Leave all selected to compare batches, or pick one batch for inspection.",
        )
        condition_filter = st.selectbox(
            "Storage Condition Filter",
            options=[active_product.long_term_condition, active_product.accelerated_condition, "All"],
            index=0,
        )
    else:
        selected_product_id = None
        active_product = None
        active_specs = {}
        batch_ids_all = []
        cond_choices = DEFAULT_STORAGE_CONDITIONS
        selected_batches = []
        condition_filter = "30°C / 75% RH"

    st.divider()
    with st.expander("Database Controls"):
        st.caption("Reset to the default 7-product dataset (3 demo + 4 real PMC studies).")
        if st.button("Reset Demo Dataset", type="secondary"):
            with SessionLocal() as db:
                seed_database(db, force=True)
                try:
                    from import_and_train_real_data import ensure_literature_data

                    ensure_literature_data(db)
                except Exception:
                    pass
            st.success("Default dataset restored!")
            st.rerun()

    st.caption(
        "Scope: Solid oral **Tablets** only (v1). Schema supports adding future dosage forms "
        "(syrups, suspensions, injections) and impurity testing."
    )


# ------------------------------------------------------------------
# Header Banner + Active Product Specification Bar
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>PharmaStability AI — Medicine Strength & Shelf-Life Predictor</h1>
        <p>Product-specific specification validation | Out-of-Trend (OOT) early warnings | Per-product AI forecasting (6–12m to 24/30/36m) with root-cause guidance</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if active_product:
    spec_text = '<span class="spec-sep">|</span>'.join(
        f'<span class="spec-item">{tname}:</span> {_format_spec_limit(sp)}'
        for tname, sp in active_specs.items()
    )
    st.markdown(
        f"**Active Product:** `{active_product.product_id}` — **{active_product.display_name}** "
        f"| Packaging: **{active_product.packaging_type}** | Labeled Shelf Life: **{active_product.shelf_life_months} months**"
    )
    st.markdown(
        f'<div class="spec-line"><strong>Approved Specifications:</strong>&nbsp;&nbsp;{spec_text}</div>',
        unsafe_allow_html=True,
    )


# ==================================================================
# PAGE 1: OVERVIEW & ALERTS
# ==================================================================
if page == "Overview & Alerts":
    if not active_product:
        st.info("No products found. Go to **Product & Batch Master** to add your first tablet product.")
        st.stop()

    with SessionLocal() as db:
        df_val, _ = load_validated_dataframe(
            db,
            product_id=selected_product_id,
            batch_ids=selected_batches or None,
            storage_condition=condition_filter,
        )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _render_kpi("Products", str(sys_overview["products"]), "Tablet Master")
    with c2:
        _render_kpi("Batches (View)", str(len(selected_batches)), f"of {len(batch_ids_all)} for product")
    with c3:
        _render_kpi("Test Points", str(len(df_val)), f"Condition: {condition_filter}")
    with c4:
        if not df_val.empty:
            p_cnt = int((df_val["overall_status"] == "PASS").sum())
            f_cnt = int((df_val["overall_status"] == "FAIL").sum())
            pr = (p_cnt / max(1, p_cnt + f_cnt)) * 100
        else:
            pr = 100.0
        _render_kpi(
            "Pass Rate",
            f"{pr:.1f}%",
            "Against product limits",
            value_color="#15803D" if pr >= 95 else ("#B45309" if pr >= 85 else "#B91C1C"),
        )
    with c5:
        oos_n = int((df_val["overall_status"] == "FAIL").sum()) if not df_val.empty else 0
        _render_kpi(
            "OOS Flags",
            str(oos_n),
            "Spec breaches (FAIL)",
            value_color="#DC2626" if oos_n > 0 else "#15803D",
        )
    with c6:
        oot_n = int(df_val["oot_flag"].sum()) if not df_val.empty else 0
        _render_kpi(
            "OOT Alerts",
            str(oot_n),
            "Sudden shifts / outliers",
            value_color="#D97706" if oot_n > 0 else "#15803D",
        )

    st.markdown("### Active Quality Alerts (OOS & OOT)")
    if df_val.empty:
        st.info("No stability results match your current filter.")
    else:
        alerts_df = df_val[(df_val["overall_status"] == "FAIL") | (df_val["oot_flag"])].copy()
        if alerts_df.empty:
            st.success("All selected measurements are **PASS** and within normal historical trends.")
        else:
            display_cols = [
                "batch_id",
                "storage_condition",
                "time_point_month",
                "overall_status",
                "assay",
                "dissolution",
                "impurities",
                "hardness",
                "friability",
                "oos_details",
                "oot_details",
            ]
            st.dataframe(
                alerts_df[display_cols].rename(
                    columns={
                        "batch_id": "Batch",
                        "storage_condition": "Condition",
                        "time_point_month": "Month",
                        "overall_status": "Spec Status",
                        "assay": "Assay (%)",
                        "dissolution": "Dissolution (%)",
                        "impurities": "Impurities (%)",
                        "hardness": "Hardness",
                        "friability": "Friability (%)",
                        "oos_details": "OOS Reason",
                        "oot_details": "OOT Warning",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        st.markdown("### Batch Risk Snapshot (AI Preview)")
        with SessionLocal() as db:
            cond_for_risk = (
                active_product.long_term_condition if condition_filter == "All" else condition_filter
            )
            rm_df = batch_risk_matrix(db, selected_product_id, cond_for_risk)
        if not rm_df.empty:
            st.caption(f"Per-product AI risk ranking under **{cond_for_risk}** (isolated to `{selected_product_id}`).")
            st.dataframe(rm_df, width="stretch", hide_index=True)

        with st.expander("View Complete Validated Results Table"):
            show_cols = [
                "batch_id",
                "storage_condition",
                "time_point_month",
                "assay",
                "dissolution",
                "hardness",
                "friability",
                "disintegration",
                "impurities",
                "overall_status",
                "oot_flag",
                "tested_date",
                "notes",
            ]
            st.dataframe(df_val[show_cols], width="stretch", hide_index=True)


# ==================================================================
# PAGE 2: TREND CHARTS & VALIDATION
# ==================================================================
elif page == "Trend Charts & Validation":
    if not active_product:
        st.info("Select or create a product first.")
        st.stop()

    with SessionLocal() as db:
        df_val, spec_map = load_validated_dataframe(
            db,
            product_id=selected_product_id,
            batch_ids=selected_batches or None,
            storage_condition=condition_filter,
        )

    st.markdown("### Interactive Stability Trend Charts")
    st.caption(
        "Product-specific specification limits (dotted/dashed red lines), **red X marker** = Out-of-Spec (FAIL), "
        "**amber hollow diamond marker** = Out-of-Trend (OOT sudden drop, drift, or historical outlier)."
    )

    compare_split = st.checkbox(
        "Show side-by-side comparison of Long-Term (30°C) vs Accelerated (40°C)",
        value=False,
    )

    if compare_split:
        param_pick = st.selectbox("Parameter to compare", list(TEST_PARAMETERS.keys()), index=0)
        with SessionLocal() as db:
            df_lt, _ = load_validated_dataframe(
                db, selected_product_id, selected_batches or None, active_product.long_term_condition
            )
            df_ac, _ = load_validated_dataframe(
                db, selected_product_id, selected_batches or None, active_product.accelerated_condition
            )
        col_l, col_r = st.columns(2)
        with col_l:
            fig_lt = build_trend_chart(
                df_lt, param_pick, spec_map.get(param_pick), active_product.long_term_condition, height=400
            )
            st.plotly_chart(fig_lt, use_container_width=True, theme=None)
        with col_r:
            fig_ac = build_trend_chart(
                df_ac, param_pick, spec_map.get(param_pick), active_product.accelerated_condition, height=400
            )
            st.plotly_chart(fig_ac, use_container_width=True, theme=None)
    else:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(
                build_trend_chart(df_val, "Assay", spec_map.get("Assay"), condition_filter),
                use_container_width=True,
                theme=None,
            )
        with r1c2:
            st.plotly_chart(
                build_trend_chart(df_val, "Dissolution", spec_map.get("Dissolution"), condition_filter),
                use_container_width=True,
                theme=None,
            )

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.plotly_chart(
                build_trend_chart(df_val, "Hardness", spec_map.get("Hardness"), condition_filter),
                use_container_width=True,
                theme=None,
            )
        with r2c2:
            st.plotly_chart(
                build_trend_chart(df_val, "Friability", spec_map.get("Friability"), condition_filter),
                use_container_width=True,
                theme=None,
            )

        r3c1, r3c2 = st.columns(2)
        with r3c1:
            st.plotly_chart(
                build_trend_chart(df_val, "Disintegration", spec_map.get("Disintegration"), condition_filter, height=340),
                use_container_width=True,
                theme=None,
            )
        with r3c2:
            st.plotly_chart(
                build_trend_chart(df_val, "Impurities", spec_map.get("Impurities"), condition_filter, height=340),
                use_container_width=True,
                theme=None,
            )


# ==================================================================
# PAGE 3: AI EFFECTIVENESS PREDICTOR
# ==================================================================
elif page == "AI Effectiveness Predictor":
    if not active_product:
        st.info("Select or create a product first.")
        st.stop()

    st.markdown("### AI Medicine Strength & Shelf-Life Predictor")
    st.caption(
        f"Strictly isolated per product: trains **only** on historical **{active_product.product_name} "
        f"{active_product.strength}** batches under the chosen storage condition."
    )

    p_col1, p_col2, p_col3, p_col4 = st.columns([1.4, 1.2, 1.1, 1.2])
    with p_col1:
        input_mode = st.radio(
            "Input Mode",
            ["Existing Batch", "Manual 6–12m What-If Input"],
            horizontal=True,
        )
    with p_col2:
        pred_cond = st.selectbox(
            "Storage Condition",
            options=[active_product.long_term_condition, active_product.accelerated_condition],
            index=0,
        )
    with p_col3:
        model_choice = st.selectbox(
            "ML Model",
            options=["auto", "linear", "ridge_poly", "random_forest"],
            format_func=lambda m: {
                "auto": "Auto (Best CV)",
                "linear": "Linear Kinetics (ICH Q1E)",
                "ridge_poly": "Ridge Polynomial (Deg 2)",
                "random_forest": "Random Forest + Linear Tail",
            }[m],
        )
    with p_col4:
        horizon_max = st.select_slider(
            "Predict up to (Months)",
            options=[24, 30, 36, 42, 48],
            value=36,
        )

    horizon_months = [m for m in [12, 18, 24, 30, 36, 42, 48] if m <= horizon_max]
    target_batch_id = None
    manual_pts = None

    if input_mode == "Existing Batch":
        batch_choices = ["(Product Average)"] + batch_ids_all
        # Default to an ongoing short-history batch (e.g. 2501) if present
        default_idx = 0
        for i, bid in enumerate(batch_choices):
            if "2501" in bid:
                default_idx = i
                break
        picked_batch = st.selectbox(
            "Select Batch to Predict",
            options=batch_choices,
            index=default_idx,
            help="Pick an ongoing batch (e.g., 6–12 months data) to predict its future strength at 18/24/30/36 months.",
        )
        target_batch_id = None if picked_batch == "(Product Average)" else picked_batch
    else:
        st.info(
            "Enter the manufacturer's observed measurements (e.g., 0, 3, 6, and 12 months). "
            "The model will calibrate against historical batches of this exact product and predict future performance."
        )
        default_manual = pd.DataFrame(
            [
                {"time_point_month": 0, "assay": 99.8, "dissolution": 94.0, "impurities": 0.14, "hardness": 6.4, "friability": 0.28, "disintegration": 5.5},
                {"time_point_month": 3, "assay": 99.1, "dissolution": 92.5, "impurities": 0.21, "hardness": 6.7, "friability": 0.32, "disintegration": 6.0},
                {"time_point_month": 6, "assay": 98.4, "dissolution": 90.8, "impurities": 0.29, "hardness": 7.0, "friability": 0.38, "disintegration": 6.8},
                {"time_point_month": 12, "assay": 97.1, "dissolution": 87.9, "impurities": 0.45, "hardness": 7.5, "friability": 0.46, "disintegration": 7.9},
            ]
        )
        edited_manual = st.data_editor(
            default_manual,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "time_point_month": st.column_config.NumberColumn("Month", min_value=0, max_value=60, step=1),
                "assay": st.column_config.NumberColumn("Assay (%)", format="%.2f"),
                "dissolution": st.column_config.NumberColumn("Dissolution (%)", format="%.2f"),
                "impurities": st.column_config.NumberColumn("Impurities (%)", format="%.2f"),
                "hardness": st.column_config.NumberColumn("Hardness (kg/cm²)", format="%.2f"),
                "friability": st.column_config.NumberColumn("Friability (%)", format="%.2f"),
                "disintegration": st.column_config.NumberColumn("Disintegration (min)", format="%.2f"),
            },
        )
        manual_pts = edited_manual.dropna(subset=["time_point_month"]).to_dict(orient="records")

    # Run prediction
    with SessionLocal() as db:
        res = predict_stability(
            db=db,
            product_id=selected_product_id,
            storage_condition=pred_cond,
            batch_id=target_batch_id,
            manual_points=manual_pts,
            horizon_months=horizon_months,
            model_type=model_choice,
        )
        hist_df = _load_product_condition_df(db, selected_product_id, pred_cond)
        if target_batch_id and not hist_df.empty:
            hist_df = hist_df[hist_df["batch_id"] != target_batch_id]

    if not res.get("ok"):
        st.error(res.get("error", "Prediction failed."))
        st.stop()

    # Summary KPI cards
    assay_fc = res["forecasts"].get("Assay", {})
    diss_fc = res["forecasts"].get("Dissolution", {})
    imp_fc = res["forecasts"].get("Impurities", {})
    a24 = next((h for h in assay_fc.get("horizon_predictions", []) if h["month"] == 24), None)
    d24 = next((h for h in diss_fc.get("horizon_predictions", []) if h["month"] == 24), None)
    i24 = next((h for h in imp_fc.get("horizon_predictions", []) if h["month"] == 24), None)

    risk_lvl = res["risk_level"]
    risk_cls = f"risk-text-{risk_lvl.lower()}"
    risk_color = "#15803D" if risk_lvl == "Low" else ("#B45309" if risk_lvl == "Medium" else "#DC2626")

    st.markdown(
        f"**Prediction Summary:** <span class='{risk_cls}'>{risk_lvl} Risk ({res['risk_score']}/100)</span> "
        f"&nbsp; | &nbsp; Trained on **{res['historical_batches_used']}** historical `{res['product_id']}` batch(es) "
        f"({res['historical_rows_used']} points) &nbsp; | &nbsp; Latest input: **Month {res['latest_observed_month']:g}**",
        unsafe_allow_html=True,
    )
    st.markdown("")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _render_kpi(
            "Pred. Assay @ 24m",
            f"{a24['predicted']:.2f}%" if a24 else "—",
            f"95% CI [{a24['lower_95']:.1f}, {a24['upper_95']:.1f}]" if a24 else "",
            value_color="#DC2626" if (a24 and a24["status"] == "FAIL") else "#0F172A",
        )
    with k2:
        _render_kpi(
            "Pred. Impurities @ 24m",
            f"{i24['predicted']:.2f}%" if i24 else "—",
            f"Spec ≤ {imp_fc.get('upper_limit', '?')}%" if (i24 and imp_fc.get("upper_limit") is not None) else "No impurity data",
            value_color="#DC2626" if (i24 and i24["status"] == "FAIL") else ("#B45309" if (i24 and i24["status"] == "AT RISK") else "#0F172A"),
        )
    with k3:
        _render_kpi(
            "Pred. Diss. @ 24m",
            f"{d24['predicted']:.1f}%" if d24 else "—",
            f"Spec ≥ {diss_fc.get('lower_limit', '?')}%" if (d24 and diss_fc.get("lower_limit") is not None) else "No dissolution data",
            value_color="#DC2626" if (d24 and d24["status"] == "FAIL") else "#0F172A",
        )
    with k4:
        sl_cons = res["estimated_shelf_life_95_months"]
        sl_mean = res["estimated_shelf_life_mean_months"]
        _render_kpi(
            "Est. Shelf Life (95% LCB)",
            f"{sl_cons:.0f} mo" if sl_cons is not None else f">{horizon_max} mo",
            f"Mean crossing: {sl_mean:.0f} mo" if sl_mean is not None else f"Labeled: {res['labeled_shelf_life_months']} mo",
            value_color=risk_color,
        )
    with k5:
        rem_cons = res["remaining_shelf_life_95_months"]
        _render_kpi(
            "Remaining Shelf Life",
            f"{rem_cons:.0f} mo" if rem_cons is not None else f">{max(0, horizon_max - int(res['latest_observed_month']))} mo",
            f"From Month {res['latest_observed_month']:g} (conservative)",
            value_color=risk_color,
        )

    # Forecast Charts
    st.markdown("### Forecast Trajectory & 95% Confidence Band")
    available_params = [p for p, fc in res["forecasts"].items() if fc.get("available")]
    chart_tabs = st.tabs(available_params)
    for tab, pname in zip(chart_tabs, available_params):
        with tab:
            fc = res["forecasts"][pname]
            st.plotly_chart(
                build_forecast_chart(
                    fc=fc,
                    labeled_shelf_life=res["labeled_shelf_life_months"],
                    storage_condition=pred_cond,
                    input_label=res["input_label"],
                    hist_df=hist_df,
                ),
                use_container_width=True,
                theme=None,
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Model Selected", fc["model_used"].replace("_", " ").title())
            mc2.metric("CV R² Score", f"{fc['r2']:.3f}")
            mc3.metric("CV MAE", f"{fc['mae']:.3f} {fc['unit']}")
            mc4.metric("Degradation Rate", f"{fc['slope_per_month']:+.4f} {fc['unit']}/mo")
            st.caption(fc["calibration_note"])

            hp_df = pd.DataFrame(fc["horizon_predictions"]).rename(
                columns={
                    "month": "Month",
                    "predicted": f"Predicted ({fc['unit']})",
                    "lower_95": "95% Lower",
                    "upper_95": "95% Upper",
                    "status": "Projected Status",
                }
            )
            st.dataframe(hp_df, width="stretch", hide_index=True)

    # Explainability Section: How it happened, Why it happened, What to do to prevent it
    st.markdown("### Explanation: How It Happened, Why It Happened & How to Prevent It")
    exp = res["explanation"]
    st.markdown(f"**Executive Summary:** {exp['summary']}")

    def _md_bold_to_html(text: str) -> str:
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        items_html = "".join(f"<li>{_md_bold_to_html(p)}</li>" for p in exp["how_it_happened"])
        st.markdown(
            f'<div class="explain-card"><h4>How It Happened</h4><ul>{items_html}</ul></div>',
            unsafe_allow_html=True,
        )
    with ec2:
        items_html = "".join(f"<li>{_md_bold_to_html(p)}</li>" for p in exp["why_it_happened"])
        st.markdown(
            f'<div class="explain-card explain-why"><h4>Why It Happened</h4><ul>{items_html}</ul></div>',
            unsafe_allow_html=True,
        )
    with ec3:
        items_html = "".join(f"<li>{_md_bold_to_html(p)}</li>" for p in exp["how_to_prevent"])
        st.markdown(
            f'<div class="explain-card explain-prevent"><h4>How to Prevent It (CAPA)</h4><ul>{items_html}</ul></div>',
            unsafe_allow_html=True,
        )

    # Risk Factor Breakdown + Accelerated Comparison + Download
    rc_l, rc_r = st.columns([2, 1])
    with rc_l:
        with st.expander("View Risk Score Factor Breakdown"):
            for f in res["risk_factors"]:
                st.write(f"- {f}")
    with rc_r:
        report_md = _build_markdown_report(res)
        st.download_button(
            "Download Prediction Report (.md)",
            data=report_md.encode("utf-8"),
            file_name=f"{res['product_id']}_{res['batch_id'] or 'forecast'}_report.md",
            mime="text/markdown",
        )


# ==================================================================
# PAGE 4: UPLOAD STABILITY DATA (CSV / Excel)
# ==================================================================
elif page == "Upload Stability Data":
    if not active_product:
        st.info("Create a product in **Product & Batch Master** before uploading stability data.")
        st.stop()

    st.markdown(f"### Upload Stability Data — `{active_product.product_id}` ({active_product.display_name})")
    st.caption(
        "Upload a `.csv`, `.xlsx`, or `.xls` file. Headers like `Assay (%)`, `Month`, `Condition`, "
        "`Batch No` are automatically mapped and validated against this product's exact specifications."
    )

    t1, t2 = st.columns(2)
    with t1:
        st.download_button(
            "Download CSV Template",
            data=build_template_bytes(active_product.product_id, fmt="csv"),
            file_name=f"{active_product.product_id}_stability_template.csv",
            mime="text/csv",
        )
    with t2:
        st.download_button(
            "Download Excel Template (.xlsx)",
            data=build_template_bytes(active_product.product_id, fmt="xlsx"),
            file_name=f"{active_product.product_id}_stability_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    st.divider()
    uploaded = st.file_uploader(
        "Choose a CSV or Excel stability file",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded is not None:
        try:
            parsed_df = parse_uploaded_file(uploaded.getvalue(), uploaded.name)
            st.success(f"Loaded **{len(parsed_df)}** rows from `{uploaded.name}`.")

            with SessionLocal() as db:
                preview_df, val_errors = preview_validation(db, parsed_df, active_product.product_id)

            if val_errors:
                for e in val_errors:
                    st.error(e)
            else:
                st.markdown("#### Preview & Automatic Spec Validation")
                st.dataframe(preview_df, width="stretch", hide_index=True)

                opt1, opt2 = st.columns(2)
                auto_create = opt1.checkbox("Auto-create missing batches in Batch Master", value=True)
                upsert = opt2.checkbox("Update existing records for same (batch, condition, month)", value=True)

                if st.button("Commit Validated Data to Database", type="primary"):
                    with SessionLocal() as db:
                        summary = ingest_dataframe(
                            db,
                            parsed_df,
                            default_product_id=active_product.product_id,
                            auto_create_batches=auto_create,
                            upsert_existing=upsert,
                        )
                    st.success(
                        f"Upload complete! Inserted: **{summary.inserted}** | Updated: **{summary.updated}** | "
                        f"Skipped: **{summary.skipped}** | OOS rows flagged: **{summary.oos_count}**"
                    )
                    if summary.created_batches:
                        st.info(f"Auto-created batch(es): {', '.join(summary.created_batches)}")
                    if summary.errors:
                        with st.expander("View row-level errors"):
                            for err in summary.errors:
                                st.write(f"- {err}")
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

    st.divider()
    st.markdown("### Quick Manual Single Entry")
    with st.form("manual_result_form"):
        mc1, mc2, mc3, mc4 = st.columns(4)
        m_batch = mc1.selectbox("Batch", options=batch_ids_all if batch_ids_all else ["(create batch first)"])
        m_cond = mc2.selectbox("Storage Condition", options=[active_product.long_term_condition, active_product.accelerated_condition])
        m_month = mc3.number_input("Time Point (Month)", min_value=0.0, max_value=120.0, value=18.0, step=3.0)
        m_date = mc4.date_input("Tested Date", value=date.today())

        vc1, vc2, vc3, vc4, vc5, vc6 = st.columns(6)
        v_assay = vc1.number_input("Assay (%)", min_value=0.0, max_value=150.0, value=98.5, step=0.1)
        v_diss = vc2.number_input("Dissolution (%)", min_value=0.0, max_value=120.0, value=91.0, step=0.1)
        v_imp = vc3.number_input("Impurities (%)", min_value=0.0, max_value=100.0, value=0.35, step=0.05)
        v_hard = vc4.number_input("Hardness (kg/cm²)", min_value=0.0, max_value=40.0, value=6.8, step=0.1)
        v_fria = vc5.number_input("Friability (%)", min_value=0.0, max_value=20.0, value=0.35, step=0.01)
        v_dt = vc6.number_input("Disintegration (min)", min_value=0.0, max_value=120.0, value=6.5, step=0.1)
        v_notes = st.text_input("Lab Notes / Observations", placeholder="e.g., 18-month scheduled stability pull")

        submitted = st.form_submit_button("Save Measurement")
        if submitted:
            if not batch_ids_all:
                st.error("Create a batch in Product & Batch Master first.")
            else:
                with SessionLocal() as db:
                    existing = db.scalar(
                        select(StabilityResult).where(
                            StabilityResult.batch_id == m_batch,
                            StabilityResult.storage_condition == m_cond,
                            StabilityResult.time_point_month == float(m_month),
                        )
                    )
                    if existing:
                        existing.assay = v_assay
                        existing.dissolution = v_diss
                        existing.impurities = v_imp
                        existing.hardness = v_hard
                        existing.friability = v_fria
                        existing.disintegration = v_dt
                        existing.tested_date = m_date
                        existing.notes = v_notes
                    else:
                        db.add(
                            StabilityResult(
                                batch_id=m_batch,
                                storage_condition=m_cond,
                                time_point_month=float(m_month),
                                assay=v_assay,
                                dissolution=v_diss,
                                impurities=v_imp,
                                hardness=v_hard,
                                friability=v_fria,
                                disintegration=v_dt,
                                tested_date=m_date,
                                notes=v_notes,
                            )
                        )
                    db.commit()
                st.success(f"Saved Month {m_month:g} result for **{m_batch}** ({m_cond})!")
                st.rerun()


# ==================================================================
# PAGE 5: PRODUCT, SPECIFICATION & BATCH MASTER
# ==================================================================
elif page == "Product & Batch Master":
    tab_prod, tab_spec, tab_batch = st.tabs(
        ["Product Master", "Specification Master", "Batch Master"]
    )

    with tab_prod:
        st.markdown("### Existing Products")
        with SessionLocal() as db:
            prods = db.scalars(select(Product).order_by(Product.product_id)).all()
            prod_df = pd.DataFrame(
                [
                    {
                        "Product ID": p.product_id,
                        "Product Name": p.product_name,
                        "Strength": p.strength,
                        "Dosage Form": p.dosage_form,
                        "Packaging": p.packaging_type,
                        "Shelf Life (mo)": p.shelf_life_months,
                        "Long-Term": p.long_term_condition,
                        "Accelerated": p.accelerated_condition,
                    }
                    for p in prods
                ]
            )
        st.dataframe(prod_df, width="stretch", hide_index=True)

        st.markdown("### Add New Product")
        with st.form("add_product_form"):
            pc1, pc2, pc3 = st.columns(3)
            np_id = pc1.text_input("Product ID*", placeholder="e.g., AML-5")
            np_name = pc2.text_input("Product Name*", placeholder="e.g., Amlodipine")
            np_strength = pc3.text_input("Strength*", placeholder="e.g., 5 mg")

            pc4, pc5, pc6 = st.columns(3)
            np_form = pc4.selectbox("Dosage Form (v1: Tablet)", ["Tablet", "Film-Coated Tablet", "Dispersible Tablet"])
            np_pack = pc5.text_input("Packaging Type", value="Alu-Alu Blister")
            np_shelf = pc6.number_input("Shelf Life (Months)", min_value=6, max_value=60, value=24, step=6)

            pc7, pc8 = st.columns(2)
            np_lt = pc7.text_input("Long-Term Condition", value="30°C / 75% RH")
            np_ac = pc8.text_input("Accelerated Condition", value="40°C / 75% RH")
            np_desc = st.text_area("Description / Formulation Notes", height=70)

            st.markdown("**Initial Product-Specific Specifications**")
            sc1, sc2, sc3, sc4, sc5, sc6 = st.columns(6)
            sp_assay_lo = sc1.number_input("Assay LSL (%)", value=95.0, step=0.5)
            sp_assay_hi = sc1.number_input("Assay USL (%)", value=105.0, step=0.5)
            sp_diss_lo = sc2.number_input("Dissolution LSL (%)", value=80.0, step=1.0)
            sp_imp_hi = sc3.number_input("Impurities USL (%)", value=2.0, step=0.1)
            sp_hard_lo = sc4.number_input("Hardness LSL", value=5.0, step=0.5)
            sp_hard_hi = sc4.number_input("Hardness USL", value=8.0, step=0.5)
            sp_fria_hi = sc5.number_input("Friability USL (%)", value=1.0, step=0.1)
            sp_dt_hi = sc6.number_input("Disintegration USL (min)", value=15.0, step=1.0)

            if st.form_submit_button("Create Product & Specifications", type="primary"):
                if not np_id.strip() or not np_name.strip() or not np_strength.strip():
                    st.error("Product ID, Name, and Strength are required.")
                else:
                    pid_clean = np_id.strip().upper()
                    with SessionLocal() as db:
                        if db.get(Product, pid_clean):
                            st.error(f"Product ID `{pid_clean}` already exists.")
                        else:
                            db.add(
                                Product(
                                    product_id=pid_clean,
                                    product_name=np_name.strip(),
                                    strength=np_strength.strip(),
                                    dosage_form=np_form,
                                    packaging_type=np_pack.strip(),
                                    shelf_life_months=int(np_shelf),
                                    long_term_condition=np_lt.strip(),
                                    accelerated_condition=np_ac.strip(),
                                    description=np_desc.strip() or None,
                                )
                            )
                            db.add_all(
                                [
                                    Specification(product_id=pid_clean, test_name="Assay", lower_limit=sp_assay_lo, upper_limit=sp_assay_hi, unit="%"),
                                    Specification(product_id=pid_clean, test_name="Dissolution", lower_limit=sp_diss_lo, upper_limit=100.0, unit="%"),
                                    Specification(product_id=pid_clean, test_name="Impurities", lower_limit=0.0, upper_limit=sp_imp_hi, unit="%"),
                                    Specification(product_id=pid_clean, test_name="Hardness", lower_limit=sp_hard_lo, upper_limit=sp_hard_hi, unit="kg/cm²"),
                                    Specification(product_id=pid_clean, test_name="Friability", lower_limit=0.0, upper_limit=sp_fria_hi, unit="%"),
                                    Specification(product_id=pid_clean, test_name="Disintegration", lower_limit=0.0, upper_limit=sp_dt_hi, unit="min"),
                                ]
                            )
                            db.commit()
                            st.success(f"Created product **{pid_clean}** with product-specific specifications!")
                            st.rerun()

    with tab_spec:
        if not active_product:
            st.info("Select a product first.")
        else:
            st.markdown(f"### Edit Specifications — `{active_product.product_id}` ({active_product.display_name})")
            with SessionLocal() as db:
                spec_rows = db.scalars(
                    select(Specification)
                    .where(Specification.product_id == active_product.product_id)
                    .order_by(Specification.test_name)
                ).all()
                spec_df = pd.DataFrame(
                    [
                        {
                            "test_name": s.test_name,
                            "lower_limit": s.lower_limit,
                            "upper_limit": s.upper_limit,
                            "unit": s.unit,
                        }
                        for s in spec_rows
                    ]
                )
            edited_specs = st.data_editor(
                spec_df,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                column_config={
                    "test_name": st.column_config.TextColumn("Test Name"),
                    "lower_limit": st.column_config.NumberColumn("Lower Limit (LSL)", format="%.2f"),
                    "upper_limit": st.column_config.NumberColumn("Upper Limit (USL)", format="%.2f"),
                    "unit": st.column_config.TextColumn("Unit"),
                },
            )
            if st.button("Save Updated Specifications", type="primary"):
                with SessionLocal() as db:
                    db.query(Specification).filter(
                        Specification.product_id == active_product.product_id
                    ).delete()
                    for _, r in edited_specs.iterrows():
                        if pd.isna(r.get("test_name")) or not str(r.get("test_name")).strip():
                            continue
                        db.add(
                            Specification(
                                product_id=active_product.product_id,
                                test_name=str(r["test_name"]).strip(),
                                lower_limit=None if pd.isna(r.get("lower_limit")) else float(r["lower_limit"]),
                                upper_limit=None if pd.isna(r.get("upper_limit")) else float(r["upper_limit"]),
                                unit=str(r.get("unit", "%")).strip() or "%",
                            )
                        )
                    db.commit()
                st.success("Specifications updated! All charts and validations now use the new limits.")
                st.rerun()

    with tab_batch:
        if not active_product:
            st.info("Select a product first.")
        else:
            st.markdown(f"### Batches for `{active_product.product_id}` ({active_product.display_name})")
            with SessionLocal() as db:
                b_rows = db.scalars(
                    select(Batch)
                    .where(Batch.product_id == active_product.product_id)
                    .order_by(Batch.batch_id)
                ).all()
                b_df = pd.DataFrame(
                    [
                        {
                            "Batch ID": b.batch_id,
                            "Mfg Date": b.manufacturing_date,
                            "Expiry Date": b.expiry_date,
                            "Batch Size": b.batch_size,
                            "Packaging": b.packaging_type,
                            "Notes": b.notes,
                        }
                        for b in b_rows
                    ]
                )
            st.dataframe(b_df, width="stretch", hide_index=True)

            st.markdown("### Register New Batch")
            with st.form("add_batch_form"):
                bc1, bc2, bc3 = st.columns(3)
                nb_id = bc1.text_input("Batch ID*", placeholder=f"e.g., {active_product.product_id}-2601")
                nb_mfg = bc2.date_input("Manufacturing Date", value=date.today())
                nb_exp = bc3.date_input(
                    "Expiry Date",
                    value=date.today() + timedelta(days=int(active_product.shelf_life_months * 30.4)),
                )
                bc4, bc5 = st.columns(2)
                nb_size = bc4.text_input("Batch Size", value="400,000 tablets")
                nb_pack = bc5.text_input("Packaging Type", value=active_product.packaging_type)
                nb_notes = st.text_input("Notes", placeholder="Optional stability protocol notes")
                if st.form_submit_button("Add Batch", type="primary"):
                    if not nb_id.strip():
                        st.error("Batch ID is required.")
                    else:
                        with SessionLocal() as db:
                            if db.get(Batch, nb_id.strip()):
                                st.error("Batch ID already exists.")
                            else:
                                db.add(
                                    Batch(
                                        batch_id=nb_id.strip(),
                                        product_id=active_product.product_id,
                                        manufacturing_date=nb_mfg,
                                        expiry_date=nb_exp,
                                        batch_size=nb_size.strip() or None,
                                        packaging_type=nb_pack.strip(),
                                        notes=nb_notes.strip() or None,
                                    )
                                )
                                db.commit()
                                st.success(f"Registered batch **{nb_id.strip()}**!")
                                st.rerun()
