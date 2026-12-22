"""Per-product Pharmaceutical Stability ML Prediction & Root-Cause Explanation Engine.

Key Design Principles:
1. STRICT PRODUCT ISOLATION: Models train only on historical batches belonging
   to the exact `product_id` and `storage_condition` being queried.
2. BATCH-CALIBRATED KINETICS: Combines historical per-product degradation
   knowledge with a target batch's early time points (e.g., 0, 3, 6, 12 months)
   to project future strength/performance (18, 24, 30, 36+ months).
3. ICH Q1E-INSPIRED UNCERTAINTY: Computes 95% confidence/prediction intervals and
   reports both mean-trend and conservative 95% bound shelf-life estimates.
4. EXPLAINABLE QA/QC OUTPUT: Generates clear "How it happened", "Why it happened",
   and "How to prevent it" guidance tailored to the observed degradation pattern.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Batch, Product, StabilityResult
from backend.schemas import TEST_PARAMETERS
from backend.validation import get_product_spec_map


ModelType = Literal["auto", "linear", "ridge_poly", "random_forest"]

# Parameters forecasted in detail
FORECAST_PARAMS = ["Assay", "Dissolution", "Impurities", "Hardness", "Friability", "Disintegration"]


def _load_product_condition_df(
    db: Session,
    product_id: str,
    storage_condition: str,
) -> pd.DataFrame:
    """Load all rows strictly for one product and one storage condition."""
    stmt = (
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
        .where(
            Batch.product_id == product_id,
            StabilityResult.storage_condition == storage_condition,
        )
        .order_by(StabilityResult.batch_id, StabilityResult.time_point_month)
    )
    rows = db.execute(stmt).mappings().all()
    return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()


def _make_regressor(model_name: str):
    if model_name == "linear":
        return LinearRegression()
    if model_name == "ridge_poly":
        return make_pipeline(PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0))
    if model_name == "random_forest":
        return RandomForestRegressor(n_estimators=120, max_depth=4, random_state=42)
    return LinearRegression()


def _cross_val_score_model(X: np.ndarray, y: np.ndarray, model_name: str) -> tuple[float, float]:
    """Compute honest CV MAE and R² (falls back to in-sample if n < 6)."""
    n = len(y)
    if n < 6:
        reg = _make_regressor(model_name)
        reg.fit(X, y)
        pred = reg.predict(X)
        mae = float(mean_absolute_error(y, pred))
        r2 = float(r2_score(y, pred)) if np.std(y) > 1e-8 else 1.0
        return mae, max(-1.0, min(1.0, r2))

    n_splits = min(5, n)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = np.zeros(n, dtype=float)
    for tr_idx, va_idx in kf.split(X):
        reg = _make_regressor(model_name)
        reg.fit(X[tr_idx], y[tr_idx])
        preds[va_idx] = reg.predict(X[va_idx])
    mae = float(mean_absolute_error(y, preds))
    r2 = float(r2_score(y, preds)) if np.std(y) > 1e-8 else 0.0
    return mae, max(-1.0, min(1.0, r2))


def _fit_best_historical_model(
    df_hist: pd.DataFrame,
    col: str,
    model_type: ModelType,
) -> dict[str, Any]:
    """Fit a per-product model on historical (time_point_month -> parameter) data."""
    sub = df_hist[["batch_id", "time_point_month", col]].dropna().copy()
    if len(sub) < 2:
        return {"ok": False, "reason": "Insufficient historical data (< 2 points)."}

    # Zero-order linear slope computed across historical batches (baseline anchor)
    X_hist = sub[["time_point_month"]].values.astype(float)
    y_hist = sub[col].values.astype(float)
    linear_reg = LinearRegression().fit(X_hist, y_hist)
    hist_slope = float(linear_reg.coef_[0])
    hist_intercept = float(linear_reg.intercept_)

    # Residual standard deviation from historical linear fit for baseline uncertainty
    hist_resid = y_hist - linear_reg.predict(X_hist)
    dof = max(1, len(y_hist) - 2)
    hist_s_err = float(np.sqrt(np.sum(hist_resid**2) / dof))
    hist_s_err = max(hist_s_err, 0.08 if col not in ("friability", "impurities") else 0.02)

    # Note: Tree models (Random Forest) cannot extrapolate monotonically past max training month!
    # So for `auto` we benchmark linear vs ridge_poly (and expose RF only when explicitly chosen,
    # blending carefully with linear kinetic trend past the max observed month).
    candidates = ["linear", "ridge_poly"] if model_type == "auto" else [model_type]
    if len(sub) < 8 and "ridge_poly" in candidates and model_type == "auto":
        candidates = ["linear"]

    best_name = candidates[0]
    best_mae = float("inf")
    best_r2 = 0.0
    all_metrics: dict[str, dict[str, float]] = {}

    for cname in candidates:
        mae, r2 = _cross_val_score_model(X_hist, y_hist, cname)
        all_metrics[cname] = {"mae": round(mae, 3), "r2": round(r2, 3)}
        # Favor linear kinetics slightly unless polynomial clearly improves MAE (>5%)
        penalty = 0.0 if cname == "linear" else mae * 0.05
        if mae + penalty < best_mae:
            best_mae = mae
            best_r2 = r2
            best_name = cname

    model = _make_regressor(best_name)
    model.fit(X_hist, y_hist)

    return {
        "ok": True,
        "model_name": best_name,
        "model": model,
        "hist_slope": hist_slope,
        "hist_intercept": hist_intercept,
        "hist_s_err": hist_s_err,
        "hist_max_month": float(sub["time_point_month"].max()),
        "hist_x_mean": float(X_hist.mean()),
        "hist_sxx": float(np.sum((X_hist.flatten() - X_hist.mean()) ** 2)) or 1.0,
        "n_points": int(len(sub)),
        "n_batches": int(sub["batch_id"].nunique()),
        "mae": round(all_metrics[best_name]["mae"], 3),
        "r2": round(all_metrics[best_name]["r2"], 3),
        "all_metrics": all_metrics,
        "hist_df": sub,
    }


def _find_crossing_month(
    months: np.ndarray,
    values: np.ndarray,
    lower_limit: Optional[float],
    upper_limit: Optional[float],
    direction: str,
) -> Optional[float]:
    """Interpolate the first month where a curve breaches spec limit."""
    for i in range(1, len(months)):
        m0, m1 = float(months[i - 1]), float(months[i])
        v0, v1 = float(values[i - 1]), float(values[i])
        if direction in ("higher_better", "range") and lower_limit is not None:
            if v0 >= lower_limit and v1 < lower_limit:
                frac = (v0 - lower_limit) / (v0 - v1) if abs(v0 - v1) > 1e-9 else 0.0
                return round(m0 + frac * (m1 - m0), 1)
        if direction in ("lower_better", "range") and upper_limit is not None:
            if v0 <= upper_limit and v1 > upper_limit:
                frac = (upper_limit - v0) / (v1 - v0) if abs(v1 - v0) > 1e-9 else 0.0
                return round(m0 + frac * (m1 - m0), 1)
    # Check if already breached at t=0
    if len(months) > 0:
        v_start = float(values[0])
        if lower_limit is not None and v_start < lower_limit:
            return float(months[0])
        if upper_limit is not None and v_start > upper_limit:
            return float(months[0])
    return None


def _forecast_parameter(
    test_name: str,
    df_hist: pd.DataFrame,
    batch_points: pd.DataFrame,
    spec: Optional[dict[str, Any]],
    horizon_months: list[int],
    model_type: ModelType,
    labeled_shelf_life: int,
) -> dict[str, Any]:
    """Predict future trajectory for one QC parameter with 95% PI & shelf-life crossing."""
    meta = TEST_PARAMETERS[test_name]
    col = meta["column"]
    direction = meta["direction"]
    lower_limit = spec["lower_limit"] if spec else None
    upper_limit = spec["upper_limit"] if spec else None

    hist_fit = _fit_best_historical_model(df_hist, col, model_type)

    # Extract target batch observations if available
    b_sub = (
        batch_points[["time_point_month", col]].dropna().sort_values("time_point_month")
        if not batch_points.empty and col in batch_points.columns
        else pd.DataFrame(columns=["time_point_month", col])
    )

    if not hist_fit["ok"] and len(b_sub) < 2:
        return {
            "test_name": test_name,
            "column": col,
            "unit": meta["unit"],
            "available": False,
            "reason": "Need at least 2 observations for this parameter.",
        }

    # Build smooth month grid up to max(horizon_months, labeled_shelf_life, 48)
    max_h = max(max(horizon_months), labeled_shelf_life, 36)
    latest_obs_month = float(b_sub["time_point_month"].max()) if not b_sub.empty else 0.0
    grid_max = max(max_h, latest_obs_month + 12)
    grid = np.linspace(0.0, float(grid_max), int(grid_max) + 1)

    # Determine batch-calibrated slope & intercept (Bayesian-like shrinkage toward product history)
    batch_mode = len(b_sub) > 0
    if not hist_fit["ok"]:
        # Pure batch linear kinetic regression (no prior batches yet)
        bx = b_sub["time_point_month"].values.astype(float)
        by = b_sub[col].values.astype(float)
        lr = LinearRegression().fit(bx.reshape(-1, 1), by)
        eff_slope = float(lr.coef_[0])
        eff_intercept = float(lr.intercept_)
        resid = by - lr.predict(bx.reshape(-1, 1))
        dof = max(1, len(by) - 2)
        s_err = max(
            float(np.sqrt(np.sum(resid**2) / dof)),
            0.10 if col not in ("friability", "impurities") else 0.025,
        )
        n_eff = len(by)
        x_mean = float(bx.mean())
        sxx = float(np.sum((bx - x_mean) ** 2)) or 1.0
        hist_slope = eff_slope
        model_label = "linear (batch-only)"
        mae = float(mean_absolute_error(by, lr.predict(bx.reshape(-1, 1))))
        r2 = float(r2_score(by, lr.predict(bx.reshape(-1, 1)))) if np.std(by) > 1e-8 else 1.0
        n_points, n_batches = len(by), 1
        curve_mean = eff_intercept + eff_slope * grid
        calibration_note = (
            "Limited historical batches for this product; fitted ICH Q1E-style linear kinetic "
            "regression directly on this batch's time points."
        )
    else:
        hist_slope = hist_fit["hist_slope"]
        hist_s_err = hist_fit["hist_s_err"]
        model_label = hist_fit["model_name"]
        mae = hist_fit["mae"]
        r2 = hist_fit["r2"]
        n_points = hist_fit["n_points"]
        n_batches = hist_fit["n_batches"]

        # Predict historical curve on grid
        grid_X = grid.reshape(-1, 1)
        hist_pred = hist_fit["model"].predict(grid_X)

        # If Random Forest was selected, blend with linear extrapolation beyond max training month
        # because RF outputs flat constants past its training domain.
        hist_max_m = hist_fit["hist_max_month"]
        if model_label == "random_forest":
            edge_val = float(hist_fit["model"].predict([[hist_max_m]])[0])
            extrap_mask = grid > hist_max_m
            hist_pred[extrap_mask] = edge_val + hist_slope * (grid[extrap_mask] - hist_max_m)

        # Anchor/calibrate curve to target batch if target batch points are provided
        if batch_mode:
            bx = b_sub["time_point_month"].values.astype(float)
            by = b_sub[col].values.astype(float)

            # Level shift (intercept calibration relative to historical mean curve)
            hist_at_bx = hist_fit["model"].predict(bx.reshape(-1, 1))
            level_offset = float(np.mean(by - hist_at_bx))

            if len(b_sub) >= 2 and (bx.max() - bx.min()) >= 3.0:
                lr_b = LinearRegression().fit(bx.reshape(-1, 1), by)
                b_slope = float(lr_b.coef_[0])
                b_span = float(bx.max() - bx.min())
                # Weight target batch slope higher when it covers more months (e.g., 12m -> 0.70, 6m -> 0.50, 3m -> 0.30)
                w_batch = float(np.clip(b_span / 18.0 + 0.15, 0.25, 0.80))
                eff_slope = w_batch * b_slope + (1.0 - w_batch) * hist_slope
                slope_delta = eff_slope - hist_slope
                anchor_x = float(bx.mean())
                anchor_y = float(by.mean())

                # Use linear trend anchored at batch centroid when batch exhibits a meaningfully
                # different slope; otherwise follow calibrated ML curve
                curve_mean = hist_pred + level_offset + slope_delta * (grid - anchor_x)
                # Ensure curve respects exact batch slope anchor nicely if non-linear model diverged
                if model_label == "linear":
                    curve_mean = anchor_y + eff_slope * (grid - anchor_x)

                # Combine historical and batch residual scatter
                b_resid = by - (anchor_y + eff_slope * (bx - anchor_x))
                b_s_err = float(np.sqrt(np.mean(b_resid**2))) if len(by) > 2 else hist_s_err
                s_err = max(
                    0.55 * hist_s_err + 0.45 * b_s_err,
                    0.08 if col not in ("friability", "impurities") else 0.02,
                )
                calibration_note = (
                    f"Calibrated {model_label.replace('_', ' ')} trained on {n_batches} historical "
                    f"batch(es) using {len(b_sub)} points from this batch "
                    f"(batch weight={int(w_batch*100)}%, observed slope={b_slope:+.3f}/mo vs "
                    f"historical {hist_slope:+.3f}/mo)."
                )
            else:
                eff_slope = hist_slope
                curve_mean = hist_pred + level_offset
                s_err = hist_s_err
                calibration_note = (
                    f"Offset-anchored {model_label.replace('_', ' ')} model from {n_batches} "
                    f"historical batch(es) using {len(b_sub)} initial point(s)."
                )
            eff_intercept = float(curve_mean[0])
            n_eff = max(n_points, 4)
            x_mean = hist_fit["hist_x_mean"]
            sxx = hist_fit["hist_sxx"]
        else:
            eff_slope = hist_slope
            eff_intercept = hist_fit["hist_intercept"]
            curve_mean = hist_pred
            s_err = hist_s_err
            n_eff = max(n_points, 4)
            x_mean = hist_fit["hist_x_mean"]
            sxx = hist_fit["hist_sxx"]
            calibration_note = (
                f"Pure historical {model_label.replace('_', ' ')} forecast from {n_batches} "
                f"previous batch(es) of this product ({n_points} observations)."
            )

    # Physical clipping bounds so predictions stay scientifically sensible
    if col == "assay":
        curve_mean = np.clip(curve_mean, 0.0, 120.0)
    elif col == "dissolution":
        curve_mean = np.clip(curve_mean, 0.0, 105.0)
    elif col == "friability":
        curve_mean = np.clip(curve_mean, 0.0, 20.0)
    elif col == "impurities":
        curve_mean = np.clip(curve_mean, 0.0, 100.0)
    elif col == "disintegration":
        curve_mean = np.clip(curve_mean, 0.0, 120.0)
    elif col == "hardness":
        curve_mean = np.clip(curve_mean, 0.5, 40.0)

    # 95% Student-t prediction interval widening with extrapolation distance
    t_crit = float(stats.t.ppf(0.975, df=max(1, n_eff - 2)))
    se_pred = s_err * np.sqrt(1.0 + 1.0 / n_eff + ((grid - x_mean) ** 2) / sxx)
    # Mild extra extrapolation uncertainty beyond 1.5x max observed month
    if not b_sub.empty:
        extra_dist = np.maximum(0.0, grid - latest_obs_month)
        se_pred = se_pred + 0.015 * s_err * extra_dist
    curve_lower = curve_mean - t_crit * se_pred
    curve_upper = curve_mean + t_crit * se_pred

    # Clip intervals to physical domain
    if col in ("friability", "disintegration", "impurities"):
        curve_lower = np.maximum(0.0, curve_lower)
    if col == "dissolution":
        curve_upper = np.minimum(100.0, curve_upper)

    # Point predictions for requested horizons
    horizon_preds: list[dict[str, Any]] = []
    for h in sorted(set(horizon_months)):
        idx = int(np.argmin(np.abs(grid - float(h))))
        m_val = float(curve_mean[idx])
        lo_val = float(curve_lower[idx])
        hi_val = float(curve_upper[idx])
        status = "PASS"
        if lower_limit is not None and m_val < lower_limit:
            status = "FAIL"
        elif upper_limit is not None and m_val > upper_limit:
            status = "FAIL"
        elif lower_limit is not None and lo_val < lower_limit:
            status = "AT RISK"
        elif upper_limit is not None and hi_val > upper_limit:
            status = "AT RISK"
        horizon_preds.append(
            {
                "month": int(h),
                "predicted": round(m_val, 2),
                "lower_95": round(lo_val, 2),
                "upper_95": round(hi_val, 2),
                "status": status,
            }
        )

    # Shelf-life crossing months (mean curve & conservative 95% bound)
    mean_cross = _find_crossing_month(grid, curve_mean, lower_limit, upper_limit, direction)
    if direction == "higher_better":
        cons_cross = _find_crossing_month(grid, curve_lower, lower_limit, None, "higher_better")
    elif direction == "lower_better":
        cons_cross = _find_crossing_month(grid, curve_upper, None, upper_limit, "lower_better")
    else:
        c_lo = _find_crossing_month(grid, curve_lower, lower_limit, None, "higher_better")
        c_hi = _find_crossing_month(grid, curve_upper, None, upper_limit, "lower_better")
        candidates_c = [c for c in (c_lo, c_hi) if c is not None]
        cons_cross = min(candidates_c) if candidates_c else None

    # Compute % loss/change over 24 months
    change_24m = round(eff_slope * 24.0, 2)
    slope_ratio = (
        round(abs(eff_slope) / abs(hist_slope), 2)
        if abs(hist_slope) > 1e-4
        else 1.0
    )

    return {
        "test_name": test_name,
        "column": col,
        "unit": meta["unit"],
        "direction": direction,
        "available": True,
        "model_used": model_label,
        "n_points": n_points,
        "n_batches": n_batches,
        "mae": round(mae, 3),
        "r2": round(r2, 3),
        "slope_per_month": round(eff_slope, 4),
        "hist_slope_per_month": round(hist_slope, 4),
        "slope_ratio_vs_history": slope_ratio,
        "projected_24m_change": change_24m,
        "lower_limit": lower_limit,
        "upper_limit": upper_limit,
        "mean_crossing_month": mean_cross,
        "conservative_95_crossing_month": cons_cross,
        "horizon_predictions": horizon_preds,
        "curve": {
            "months": [round(float(x), 1) for x in grid],
            "mean": [round(float(x), 3) for x in curve_mean],
            "lower_95": [round(float(x), 3) for x in curve_lower],
            "upper_95": [round(float(x), 3) for x in curve_upper],
        },
        "observed": {
            "months": [float(x) for x in b_sub["time_point_month"].values] if not b_sub.empty else [],
            "values": [float(x) for x in b_sub[col].values] if not b_sub.empty else [],
        },
        "calibration_note": calibration_note,
    }


def _generate_explainability(
    product: Product,
    storage_condition: str,
    batch_id: Optional[str],
    forecasts: dict[str, dict[str, Any]],
    risk_level: str,
    accel_info: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Generate plain-English 'How it happened', 'Why it happened', and 'Preventive Actions'."""
    shelf_life = product.shelf_life_months
    is_accelerated = "40" in storage_condition
    how_points: list[str] = []
    why_points: list[str] = []
    prevention_points: list[str] = []

    assay_fc = forecasts.get("Assay", {})
    diss_fc = forecasts.get("Dissolution", {})
    hard_fc = forecasts.get("Hardness", {})
    fria_fc = forecasts.get("Friability", {})
    dt_fc = forecasts.get("Disintegration", {})
    imp_fc = forecasts.get("Impurities", {})

    subject = f"Batch **{batch_id}**" if batch_id else f"**{product.product_name} {product.strength}**"

    # --- Assay analysis ---
    if assay_fc.get("available"):
        s = assay_fc["slope_per_month"]
        hs = assay_fc["hist_slope_per_month"]
        ratio = assay_fc["slope_ratio_vs_history"]
        m_cross = assay_fc["mean_crossing_month"]
        c_cross = assay_fc["conservative_95_crossing_month"]

        if s < -0.05:
            speed_note = (
                f" ({ratio:.1f}× faster than this product's historical average of {hs:+.3f}%/month)"
                if ratio >= 1.25 and hs < -0.02
                else ""
            )
            how_points.append(
                f"{subject} is losing active potency (Assay) at approximately **{abs(s):.3f}% per month** "
                f"(~**{abs(s)*24:.1f}% drop over 24 months**){speed_note} under {storage_condition}."
            )
            if c_cross is not None and c_cross <= shelf_life:
                how_points.append(
                    f"Using the conservative 95% lower confidence bound (ICH Q1E approach), Assay is projected "
                    f"to cross the specification limit (**{assay_fc['lower_limit']}%**) around **Month {c_cross:.0f}**, "
                    f"before the labeled shelf life of **{shelf_life} months**."
                )
            elif m_cross is not None and m_cross <= shelf_life + 6:
                how_points.append(
                    f"The mean Assay trend stays near the threshold and may breach **{assay_fc['lower_limit']}%** "
                    f"around **Month {m_cross:.0f}**."
                )
            else:
                how_points.append(
                    f"The Assay decline rate is well-controlled and remains comfortably above the "
                    f"**{assay_fc['lower_limit']}%** limit through **{shelf_life} months**."
                )

            if risk_level in ("High", "Medium") or ratio >= 1.2:
                why_points.append(
                    "**Chemical Degradation (Hydrolysis / Oxidation):** Under elevated humidity (75% RH), "
                    "residual moisture can permeate blister seals and trigger hydrolytic or oxidative breakdown "
                    "of the API, steadily reducing tablet strength."
                )
                if is_accelerated:
                    why_points.append(
                        "**Thermal Acceleration (Arrhenius Effect):** At 40°C, reaction rate constants typically "
                        "increase ~2–4× compared to 30°C. A steeper slope at 40°C/75% RH signals heat/moisture "
                        "sensitivity rather than an immediate failure at room temperature."
                    )
                if assay_fc.get("lower_limit") and assay_fc["lower_limit"] >= 97.0:
                    why_points.append(
                        f"**Narrow Specification Window:** {product.product_name} {product.strength} has a tight "
                        f"assay floor ({assay_fc['lower_limit']}%), leaving only ~{100 - assay_fc['lower_limit']:.1f}% "
                        "margin for analytical noise and degradation."
                    )
                prevention_points.append(
                    "**Upgrade Barrier Packaging:** Switch moisture-sensitive lots from PVC/Alu to "
                    "**Alu-Alu cold-form blister** or **HDPE bottles with silica-gel desiccant** to block water vapor ingress."
                )
                prevention_points.append(
                    "**Control Formulation & Storage:** Evaluate low-moisture excipients, pH modifiers or "
                    "trace antioxidants (if oxidation-prone), and verify warehouse excursions stay below 30°C / 75% RH."
                )
                prevention_points.append(
                    "**Tighten Release Target & Monitoring:** Target initial assay near 99.5–100.5% (within USL) "
                    "and schedule an interim stability pull (e.g., Month 9 or 15) before extending shelf life."
                )
        else:
            how_points.append(
                f"Assay shows stable potency retention (**{s:+.3f}%/month**) under {storage_condition}, "
                "indicating minimal active ingredient loss."
            )

    # --- Dissolution & Hardness coupling ---
    if diss_fc.get("available"):
        ds = diss_fc["slope_per_month"]
        d_cross = diss_fc["conservative_95_crossing_month"]
        if ds < -0.15:
            how_points.append(
                f"Dissolution is declining at **{abs(ds):.2f}% per month** "
                f"(~**{abs(ds)*24:.1f}% drop over 24 months**)."
            )
            if d_cross is not None and d_cross <= shelf_life:
                how_points.append(
                    f"Dissolution may approach its minimum specification (**{diss_fc['lower_limit']}%**) "
                    f"around **Month {d_cross:.0f}** (95% conservative bound)."
                )
            hard_rising = hard_fc.get("available") and hard_fc["slope_per_month"] > 0.03
            dt_rising = dt_fc.get("available") and dt_fc["slope_per_month"] > 0.08
            if hard_rising or dt_rising:
                why_points.append(
                    "**Post-Compression Hardening & Slow Disintegration:** Rising tablet hardness and/or "
                    "longer disintegration time correlates directly with falling dissolution — commonly caused "
                    "by binder curing, moisture cycling/recrystallization, or hydrophobic lubricant (magnesium stearate) migration."
                )
                prevention_points.append(
                    "**Optimize Disintegrant & Compression:** Review superdisintegrant level (e.g., croscarmellose "
                    "sodium / SSG), reduce over-blending time with magnesium stearate, and avoid excessive compression force."
                )
            else:
                why_points.append(
                    "**Film-Coat Aging or API Wettability Change:** Even without major hardness drift, polymer "
                    "cross-linking in tablet coatings or surface hydrophobicity can slow drug release during storage."
                )
                prevention_points.append(
                    "**Stabilize Coating & Granulation:** Verify coating curing conditions, polymer moisture barrier, "
                    "and wet-granulation binder concentration during process validation."
                )

    # --- Friability / Softening ---
    if fria_fc.get("available") and fria_fc["slope_per_month"] > 0.012:
        how_points.append(
            f"Friability is creeping upward (**+{fria_fc['slope_per_month']:.3f}%/month**), "
            "pointing to slightly weaker tablet mechanical integrity over time."
        )
        why_points.append(
            "**Mechanical Weakening / Moisture Stress:** Moisture loss (drying/brittling) or minor capping/lamination "
            "tendency weakens inter-particle bonding during extended storage."
        )
        prevention_points.append(
            "**Review Compression & Tooling:** Inspect punch/die wear, pre-compression force, granulation moisture "
            "(LOD), and binder uniformity to strengthen tablet tensile strength."
        )

    # --- Total Impurities / Degradation Products ---
    if imp_fc.get("available"):
        imps = imp_fc["slope_per_month"]
        imp_cross = imp_fc["conservative_95_crossing_month"]
        imp_m_cross = imp_fc["mean_crossing_month"]
        imp_lim = imp_fc.get("upper_limit")
        if imps > 0.008:
            how_points.append(
                f"Total Impurities are rising at **{imps:+.4f}% per month** "
                f"(~**+{imps*24:.2f}% over 24 months**) under {storage_condition} — a direct, low-noise indicator of chemical breakdown."
            )
            if imp_cross is not None and imp_cross <= shelf_life and imp_lim is not None:
                how_points.append(
                    f"Using the conservative 95% upper confidence bound, Total Impurities may reach the specification limit "
                    f"(**{imp_lim:g}%**) around **Month {imp_cross:.0f}** (mean trend: "
                    f"{f'Month {imp_m_cross:.0f}' if imp_m_cross is not None else 'beyond horizon'})."
                )
            elif imp_lim is not None:
                how_points.append(
                    f"Total Impurities are projected to stay below the **{imp_lim:g}%** limit through **{shelf_life} months**."
                )
            why_points.append(
                "**Progressive Degradation Product Formation:** Rising total impurities (e.g., hydrolytic or oxidative "
                "byproducts such as p-aminophenol in paracetamol or salicylic acid in aspirin) occur even when HPLC Assay "
                "still looks flat within analytical noise."
            )
            prevention_points.append(
                "**Target Impurity Root Cause Early:** Run stability-indicating HPLC/LC-MS to identify the dominant degradant, "
                "minimize residual water content (LOD) / oxygen exposure, and consider desiccant or nitrogen-flushed Alu-Alu packaging."
            )
        else:
            how_points.append(
                f"Total Impurities show a flat trajectory (**{imps:+.4f}%/month**) under {storage_condition}, confirming strong chemical stability."
            )

    # --- Accelerated vs Long-term insight ---
    if accel_info and accel_info.get("available"):
        af = accel_info["accel_factor"]
        metric_lbl = accel_info.get("metric", "Assay")
        how_points.append(
            f"Comparing **40°C/75% RH** against **30°C/75% RH** (or 25°C/60% RH) shows an acceleration factor of **{af:.1f}×** "
            f"for {metric_lbl} ({accel_info['accel_slope']:+.4f}%/mo vs {accel_info['lt_slope']:+.4f}%/mo)."
        )
        if af >= 2.5:
            why_points.append(
                "**High Temperature Sensitivity:** Because the 40°C degradation rate is much steeper than long-term storage, "
                "heat exposure during shipping or non-climate-controlled storage can disproportionately shorten shelf life."
            )
            prevention_points.append(
                "**Cool-Chain Transit Caution:** Protect product distribution from prolonged heat excursions "
                "(>35°C) and include temperature-monitoring strips in hot-climate shipments."
            )

    if not why_points:
        why_points.append(
            "**Minimal Environmental Stress:** Observed drift is small and typical of normal solid-oral-dosage "
            "aging under controlled ICH storage conditions, suggesting good API-excipient compatibility and effective packaging."
        )
    if not prevention_points:
        prevention_points.append(
            "**Maintain Current Controls:** Continue routine ICH Q1A pull schedule (12, 18, 24, 36 months) and "
            "keep packaging integrity and storage temperature/humidity logging unchanged."
        )

    summary_line = (
        f"{risk_level} stability risk detected for {subject} at {storage_condition}."
        if risk_level != "Low"
        else f"Low stability risk: {subject} is predicted to stay within product specifications through {shelf_life} months at {storage_condition}."
    )

    return {
        "summary": summary_line,
        "how_it_happened": how_points,
        "why_it_happened": why_points,
        "how_to_prevent": prevention_points,
    }


def _compute_risk_score(
    product: Product,
    forecasts: dict[str, dict[str, Any]],
) -> tuple[str, int, list[str]]:
    """Compute transparent 0–100 Risk Score mapped to Low / Medium / High."""
    score = 8  # base baseline
    factors: list[str] = []
    shelf_life = product.shelf_life_months

    for name in ("Assay", "Dissolution", "Impurities"):
        fc = forecasts.get(name, {})
        if not fc.get("available"):
            continue
        weight = 1.0 if name == "Assay" else (0.9 if name == "Impurities" else 0.8)
        m_cross = fc.get("mean_crossing_month")
        c_cross = fc.get("conservative_95_crossing_month")
        ratio = fc.get("slope_ratio_vs_history", 1.0)

        if m_cross is not None and m_cross <= shelf_life:
            score += int(42 * weight)
            factors.append(f"{name} mean trend crosses spec at Month {m_cross:.0f} (≤ {shelf_life}m)")
        elif c_cross is not None and c_cross <= shelf_life:
            score += int(26 * weight)
            factors.append(f"{name} 95% lower bound crosses spec at Month {c_cross:.0f} (≤ {shelf_life}m)")
        elif c_cross is not None and c_cross <= shelf_life + 6:
            score += int(14 * weight)
            factors.append(f"{name} approaching limit near Month {c_cross:.0f}")

        if ratio >= 1.5:
            score += int(18 * weight)
            factors.append(f"{name} degrading {ratio:.1f}× faster than product baseline")
        elif ratio >= 1.25:
            score += int(10 * weight)
            factors.append(f"{name} slightly faster than baseline ({ratio:.1f}×)")

    # Secondary physical parameters
    for name in ("Hardness", "Friability", "Disintegration"):
        fc = forecasts.get(name, {})
        if not fc.get("available"):
            continue
        c_cross = fc.get("conservative_95_crossing_month")
        if c_cross is not None and c_cross <= shelf_life:
            score += 10
            factors.append(f"{name} 95% bound risks spec limit around Month {c_cross:.0f}")

    score = int(min(100, max(0, score)))
    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"
    if not factors:
        factors.append("All parameters remain well inside product-specific limits.")
    return level, score, factors


def _compute_accelerated_comparison(
    db: Session,
    product: Product,
    batch_id: Optional[str],
    assay_lt_slope: Optional[float],
) -> dict[str, Any]:
    """Compare accelerated vs long-term Assay slope, falling back to Total Impurities."""
    acc_cond = product.accelerated_condition
    lt_cond = product.long_term_condition
    if not batch_id:
        return {"available": False}

    def _slope_for(cond: str, col_attr: str) -> Optional[float]:
        col = getattr(StabilityResult, col_attr)
        rows = db.execute(
            select(StabilityResult.time_point_month, col).where(
                StabilityResult.batch_id == batch_id,
                StabilityResult.storage_condition == cond,
            )
        ).all()
        pts = [(float(m), float(v)) for m, v in rows if v is not None]
        if len(pts) < 2:
            return None
        X = np.array([p[0] for p in pts]).reshape(-1, 1)
        y = np.array([p[1] for p in pts])
        if np.ptp(X) < 1.0:
            return None
        return float(LinearRegression().fit(X, y).coef_[0])

    # Prefer Total Impurities when Assay is flat/noisy (positive slope)
    s_imp_acc = _slope_for(acc_cond, "impurities")
    s_imp_lt = _slope_for(lt_cond, "impurities")
    s_acc = _slope_for(acc_cond, "assay")
    s_lt = assay_lt_slope if assay_lt_slope is not None else _slope_for(lt_cond, "assay")

    if s_acc is not None and s_lt is not None and abs(s_lt) >= 1e-4 and s_acc < 0 and s_lt < 0:
        return {
            "available": True,
            "metric": "Assay degradation",
            "accel_condition": acc_cond,
            "lt_condition": lt_cond,
            "accel_slope": round(s_acc, 4),
            "lt_slope": round(s_lt, 4),
            "accel_factor": round(abs(s_acc) / abs(s_lt), 2),
        }

    if s_imp_acc is not None and s_imp_lt is not None and s_imp_lt > 1e-4 and s_imp_acc > 0:
        return {
            "available": True,
            "metric": "Total Impurities growth",
            "accel_condition": acc_cond,
            "lt_condition": lt_cond,
            "accel_slope": round(s_imp_acc, 4),
            "lt_slope": round(s_imp_lt, 4),
            "accel_factor": round(s_imp_acc / s_imp_lt, 2),
        }

    return {"available": False}


def predict_stability(
    db: Session,
    product_id: str,
    storage_condition: str,
    batch_id: Optional[str] = None,
    manual_points: Optional[list[dict[str, Any]]] = None,
    horizon_months: Optional[list[int]] = None,
    model_type: ModelType = "auto",
) -> dict[str, Any]:
    """Run full per-product stability prediction and explainability report."""
    product = db.get(Product, product_id)
    if product is None:
        return {"ok": False, "error": f"Product '{product_id}' not found."}

    if not horizon_months:
        horizon_months = [18, 24, 30, 36]
    spec_map = get_product_spec_map(db, product_id)

    df_all = _load_product_condition_df(db, product_id, storage_condition)
    if df_all.empty and not manual_points:
        return {
            "ok": False,
            "error": (
                f"No stability data found for {product.product_name} ({storage_condition}). "
                "Upload historical data or enter manual time points."
            ),
        }

    # Separate historical batches from target batch to avoid data leakage!
    if manual_points:
        batch_points = pd.DataFrame(manual_points)
        df_hist = df_all.copy()
        input_label = "Manual What-If Input"
    elif batch_id:
        batch_points = df_all[df_all["batch_id"] == batch_id].copy()
        df_hist = df_all[df_all["batch_id"] != batch_id].copy()
        # Fallback if this is the only batch in the database
        if df_hist.empty:
            df_hist = pd.DataFrame(columns=df_all.columns)
        input_label = batch_id
    else:
        batch_points = pd.DataFrame()
        df_hist = df_all.copy()
        input_label = "Product Average (All Historical Batches)"

    forecasts: dict[str, dict[str, Any]] = {}
    for test_name in FORECAST_PARAMS:
        forecasts[test_name] = _forecast_parameter(
            test_name=test_name,
            df_hist=df_hist,
            batch_points=batch_points,
            spec=spec_map.get(test_name),
            horizon_months=horizon_months,
            model_type=model_type,
            labeled_shelf_life=product.shelf_life_months,
        )

    # Estimated overall shelf life = earliest Assay/Dissolution/Impurities crossing
    mean_crossings = [
        forecasts[p]["mean_crossing_month"]
        for p in ("Assay", "Dissolution", "Impurities")
        if forecasts.get(p, {}).get("available") and forecasts[p]["mean_crossing_month"] is not None
    ]
    cons_crossings = [
        forecasts[p]["conservative_95_crossing_month"]
        for p in ("Assay", "Dissolution", "Impurities")
        if forecasts.get(p, {}).get("available")
        and forecasts[p]["conservative_95_crossing_month"] is not None
    ]

    latest_month = (
        float(batch_points["time_point_month"].max())
        if not batch_points.empty and "time_point_month" in batch_points.columns
        else 0.0
    )

    est_shelf_mean = min(mean_crossings) if mean_crossings else None
    est_shelf_cons = min(cons_crossings) if cons_crossings else None
    remaining_mean = (
        max(0.0, round(est_shelf_mean - latest_month, 1)) if est_shelf_mean is not None else None
    )
    remaining_cons = (
        max(0.0, round(est_shelf_cons - latest_month, 1)) if est_shelf_cons is not None else None
    )

    risk_level, risk_score, risk_factors = _compute_risk_score(product, forecasts)

    assay_lt_slope = (
        forecasts["Assay"]["slope_per_month"]
        if forecasts.get("Assay", {}).get("available") and storage_condition == product.long_term_condition
        else None
    )
    accel_info = _compute_accelerated_comparison(db, product, batch_id, assay_lt_slope)

    explanation = _generate_explainability(
        product=product,
        storage_condition=storage_condition,
        batch_id=batch_id if not manual_points else "Manual Input",
        forecasts=forecasts,
        risk_level=risk_level,
        accel_info=accel_info,
    )

    return {
        "ok": True,
        "product_id": product.product_id,
        "product_name": product.display_name,
        "storage_condition": storage_condition,
        "batch_id": batch_id,
        "input_label": input_label,
        "labeled_shelf_life_months": product.shelf_life_months,
        "latest_observed_month": latest_month,
        "historical_batches_used": int(df_hist["batch_id"].nunique()) if not df_hist.empty else 0,
        "historical_rows_used": int(len(df_hist)),
        "estimated_shelf_life_mean_months": est_shelf_mean,
        "estimated_shelf_life_95_months": est_shelf_cons,
        "remaining_shelf_life_mean_months": remaining_mean,
        "remaining_shelf_life_95_months": remaining_cons,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_factors": risk_factors,
        "forecasts": forecasts,
        "accelerated_comparison": accel_info,
        "explanation": explanation,
    }


def batch_risk_matrix(
    db: Session,
    product_id: str,
    storage_condition: str,
) -> pd.DataFrame:
    """Rank every batch of a product by predicted 24m/shelf-life risk."""
    batches = db.scalars(
        select(Batch)
        .where(Batch.product_id == product_id)
        .order_by(Batch.batch_id)
    ).all()
    product = db.get(Product, product_id)
    if not batches or product is None:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    target_h = [24, product.shelf_life_months] if product.shelf_life_months != 24 else [24, 30]
    for b in batches:
        res = predict_stability(
            db,
            product_id=product_id,
            storage_condition=storage_condition,
            batch_id=b.batch_id,
            horizon_months=target_h,
            model_type="auto",
        )
        if not res.get("ok"):
            continue
        assay_fc = res["forecasts"].get("Assay", {})
        diss_fc = res["forecasts"].get("Dissolution", {})
        a24 = next((h["predicted"] for h in assay_fc.get("horizon_predictions", []) if h["month"] == 24), None)
        d24 = next((h["predicted"] for h in diss_fc.get("horizon_predictions", []) if h["month"] == 24), None)
        rows.append(
            {
                "Batch ID": b.batch_id,
                "Latest Month": res["latest_observed_month"],
                "Pred. Assay @24m (%)": a24,
                "Pred. Diss. @24m (%)": d24,
                "Est. Shelf Life (95% LCB)": (
                    f"{res['estimated_shelf_life_95_months']:.0f} mo"
                    if res["estimated_shelf_life_95_months"] is not None
                    else f">{max(36, product.shelf_life_months)} mo"
                ),
                "Risk Score": res["risk_score"],
                "Risk Level": res["risk_level"],
            }
        )
    return pd.DataFrame(rows)
