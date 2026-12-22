"""Product-specific specification validation (OOS) and Out-of-Trend (OOT) detection.

IMPORTANT: Never uses universal tablet limits. Every check loads the exact
Specification Master limits belonging to the selected `product_id`.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Batch, Product, Specification, StabilityResult
from backend.schemas import TEST_PARAMETERS


def get_product_spec_map(db: Session, product_id: str) -> dict[str, dict[str, Any]]:
    """Return {test_name: {lower_limit, upper_limit, unit}} for a product."""
    specs = db.scalars(
        select(Specification).where(Specification.product_id == product_id)
    ).all()
    return {
        s.test_name: {
            "lower_limit": s.lower_limit,
            "upper_limit": s.upper_limit,
            "unit": s.unit,
        }
        for s in specs
    }


def check_value_against_spec(
    value: Optional[float],
    lower_limit: Optional[float],
    upper_limit: Optional[float],
) -> tuple[str, Optional[str]]:
    """Evaluate a single numeric measurement against LSL/USL.

    Returns (status, reason) where status is 'PASS', 'FAIL', or 'NA'.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA", None
    if lower_limit is not None and value < lower_limit:
        return "FAIL", f"Below LSL ({value:.2f} < {lower_limit:.2f})"
    if upper_limit is not None and value > upper_limit:
        return "FAIL", f"Above USL ({value:.2f} > {upper_limit:.2f})"
    return "PASS", None


def load_validated_dataframe(
    db: Session,
    product_id: str,
    batch_ids: Optional[list[str]] = None,
    storage_condition: Optional[str] = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Load stability results for a product and enrich with OOS and OOT flags.

    Returns (df, spec_map).
    """
    spec_map = get_product_spec_map(db, product_id)

    stmt = (
        select(
            StabilityResult.result_id,
            StabilityResult.batch_id,
            Batch.product_id,
            Batch.manufacturing_date,
            Batch.expiry_date,
            Batch.packaging_type,
            StabilityResult.storage_condition,
            StabilityResult.time_point_month,
            StabilityResult.assay,
            StabilityResult.dissolution,
            StabilityResult.hardness,
            StabilityResult.friability,
            StabilityResult.disintegration,
            StabilityResult.impurities,
            StabilityResult.tested_date,
            StabilityResult.notes,
        )
        .join(Batch, StabilityResult.batch_id == Batch.batch_id)
        .where(Batch.product_id == product_id)
    )

    if batch_ids:
        stmt = stmt.where(StabilityResult.batch_id.in_(batch_ids))
    if storage_condition and storage_condition != "All":
        stmt = stmt.where(StabilityResult.storage_condition == storage_condition)

    stmt = stmt.order_by(
        StabilityResult.batch_id,
        StabilityResult.storage_condition,
        StabilityResult.time_point_month,
    )

    rows = db.execute(stmt).mappings().all()
    if not rows:
        return pd.DataFrame(), spec_map

    df = pd.DataFrame([dict(r) for r in rows])

    # Load full product history at relevant conditions for z-score baseline
    hist_stmt = (
        select(
            StabilityResult.batch_id,
            StabilityResult.storage_condition,
            StabilityResult.time_point_month,
            StabilityResult.assay,
            StabilityResult.dissolution,
            StabilityResult.hardness,
            StabilityResult.friability,
            StabilityResult.disintegration,
            StabilityResult.impurities,
        )
        .join(Batch, StabilityResult.batch_id == Batch.batch_id)
        .where(Batch.product_id == product_id)
    )
    hist_rows = db.execute(hist_stmt).mappings().all()
    hist_df = pd.DataFrame([dict(r) for r in hist_rows]) if hist_rows else df.copy()

    # 1. Specification (OOS) Validation
    overall_statuses: list[str] = []
    oos_details: list[str] = []

    for idx, row in df.iterrows():
        row_fail_reasons: list[str] = []
        has_any_test = False
        for test_name, meta in TEST_PARAMETERS.items():
            col = meta["column"]
            val = row.get(col)
            spec = spec_map.get(test_name)
            if spec:
                status, reason = check_value_against_spec(
                    val, spec["lower_limit"], spec["upper_limit"]
                )
            else:
                status, reason = ("NA", None) if pd.isna(val) else ("PASS", None)
            df.at[idx, f"{col}_status"] = status
            if status != "NA":
                has_any_test = True
            if status == "FAIL" and reason:
                row_fail_reasons.append(f"{test_name}: {reason}")

        if not has_any_test:
            overall_statuses.append("NA")
        elif row_fail_reasons:
            overall_statuses.append("FAIL")
        else:
            overall_statuses.append("PASS")
        oos_details.append("; ".join(row_fail_reasons))

    df["overall_status"] = overall_statuses
    df["oos_details"] = oos_details

    # 2. Out-of-Trend (OOT) Detection
    # Simple, transparent pharmaceutical QA rules:
    # (a) Sudden jump/drop vs previous time point in the same batch & condition
    # (b) Statistical z-score > 2.0 vs historical batch distribution at same month & condition
    # (c) 3+ consecutive unfavorable shifts (drift)
    oot_flags = [False] * len(df)
    oot_reasons: list[list[str]] = [[] for _ in range(len(df))]
    oot_param_cols: list[list[str]] = [[] for _ in range(len(df))]

    # Precompute baseline stats from all batches of this product
    baseline_stats: dict[tuple[str, float, str], tuple[float, float, int]] = {}
    for test_name, meta in TEST_PARAMETERS.items():
        col = meta["column"]
        if col not in hist_df.columns:
            continue
        grouped = hist_df.groupby(["storage_condition", "time_point_month"])[col]
        for (cond, month), series in grouped:
            vals = series.dropna().values
            if len(vals) >= 3:
                std = float(np.std(vals, ddof=1))
                if std > 1e-6:
                    baseline_stats[(cond, float(month), col)] = (
                        float(np.mean(vals)),
                        std,
                        len(vals),
                    )

    df = df.reset_index(drop=True)
    for (batch_id, cond), group in df.groupby(["batch_id", "storage_condition"], sort=False):
        group_sorted = group.sort_values("time_point_month")
        indices = list(group_sorted.index)

        for test_name, meta in TEST_PARAMETERS.items():
            col = meta["column"]
            direction = meta["direction"]
            step_thresh = float(meta["oot_step_threshold"])
            prev_val: Optional[float] = None
            prev_month: Optional[float] = None
            unfav_streak = 0

            for i in indices:
                val = df.at[i, col]
                month = float(df.at[i, "time_point_month"])
                if pd.isna(val):
                    continue
                val_f = float(val)

                # Rule (a): Sudden step change vs previous time point
                if prev_val is not None and prev_month is not None:
                    delta = val_f - prev_val
                    dt = month - prev_month
                    # Normalize mild threshold scaling only if time gap is 3-6m; keep direct for sudden changes
                    is_sudden = False
                    if direction == "higher_better" and delta <= -step_thresh:
                        is_sudden = True
                    elif direction == "lower_better" and delta >= step_thresh:
                        is_sudden = True
                    elif direction == "range" and abs(delta) >= step_thresh:
                        is_sudden = True

                    if is_sudden:
                        oot_flags[i] = True
                        oot_param_cols[i].append(col)
                        oot_reasons[i].append(
                            f"{test_name} sudden shift {delta:+.2f} {meta['unit']} "
                            f"(M{prev_month:g}→M{month:g})"
                        )

                    # Rule (c): 3 consecutive *abnormally steep* unfavorable shifts
                    # (normal gentle tablet aging should NOT trigger false OOT alerts)
                    steep_unit = step_thresh * 0.28
                    if direction == "higher_better" and delta < -steep_unit:
                        unfav_streak += 1
                    elif direction == "lower_better" and delta > steep_unit:
                        unfav_streak += 1
                    else:
                        unfav_streak = 0

                    if unfav_streak >= 3:
                        oot_flags[i] = True
                        oot_param_cols[i].append(col)
                        oot_reasons[i].append(
                            f"{test_name} accelerated {unfav_streak}-step unfavorable drift"
                        )

                # Rule (b): Historical z-score outlier (same product, condition, month)
                stat = baseline_stats.get((cond, month, col))
                if stat is not None:
                    mean_v, std_v, n_v = stat
                    z = (val_f - mean_v) / std_v
                    if (
                        (direction == "higher_better" and z <= -2.0)
                        or (direction == "lower_better" and z >= 2.0)
                        or (direction == "range" and abs(z) >= 2.2)
                    ):
                        # Avoid flagging duplicate exact wording if already noted
                        oot_flags[i] = True
                        oot_param_cols[i].append(col)
                        oot_reasons[i].append(
                            f"{test_name} historical outlier (z={z:+.1f} vs {n_v} batches)"
                        )

                prev_val = val_f
                prev_month = month

    df["oot_flag"] = oot_flags
    df["oot_details"] = ["; ".join(dict.fromkeys(r)) for r in oot_reasons]
    df["oot_columns"] = [sorted(set(c)) for c in oot_param_cols]

    # Mark per-parameter OOT columns for easy Plotly marker highlighting
    for meta in TEST_PARAMETERS.values():
        col = meta["column"]
        df[f"{col}_oot"] = [col in cols for cols in df["oot_columns"]]

    return df, spec_map


def get_system_overview(db: Session) -> dict[str, Any]:
    """Compute top-level QA/QC KPI counts across the whole database."""
    products = db.scalars(select(Product)).all()
    batches = db.scalars(select(Batch)).all()
    total_results = 0
    oos_count = 0
    oot_count = 0
    pass_count = 0

    for prod in products:
        df, _ = load_validated_dataframe(db, prod.product_id)
        if df.empty:
            continue
        total_results += len(df)
        oos_count += int((df["overall_status"] == "FAIL").sum())
        pass_count += int((df["overall_status"] == "PASS").sum())
        oot_count += int(df["oot_flag"].sum())

    evaluated = pass_count + oos_count
    pass_rate = (pass_count / evaluated * 100.0) if evaluated > 0 else 100.0
    return {
        "products": len(products),
        "batches": len(batches),
        "results": total_results,
        "pass_count": pass_count,
        "oos_count": oos_count,
        "oot_count": oot_count,
        "pass_rate": round(pass_rate, 1),
    }
