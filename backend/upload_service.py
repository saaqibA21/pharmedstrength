"""CSV / Excel stability data ingestion pipeline with validation and template export."""

from __future__ import annotations

import io
import re
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Batch, Product, StabilityResult
from backend.schemas import TEST_PARAMETERS, UploadSummary
from backend.validation import check_value_against_spec, get_product_spec_map


# Flexible header normalization map so real-world lab Excel exports work smoothly
COLUMN_ALIASES: dict[str, str] = {
    "batch_id": "batch_id",
    "batch": "batch_id",
    "batch_no": "batch_id",
    "batch_number": "batch_id",
    "lot_no": "batch_id",
    "product_id": "product_id",
    "product": "product_id",
    "storage_condition": "storage_condition",
    "condition": "storage_condition",
    "storage": "storage_condition",
    "temp_rh": "storage_condition",
    "time_point_month": "time_point_month",
    "time_point": "time_point_month",
    "month": "time_point_month",
    "months": "time_point_month",
    "time_months": "time_point_month",
    "timepoint": "time_point_month",
    "assay": "assay",
    "assay_pct": "assay",
    "assay_percent": "assay",
    "potency": "assay",
    "dissolution": "dissolution",
    "dissolution_pct": "dissolution",
    "dissolution_percent": "dissolution",
    "hardness": "hardness",
    "hardness_kgcm2": "hardness",
    "hardness_kg": "hardness",
    "friability": "friability",
    "friability_pct": "friability",
    "friability_percent": "friability",
    "disintegration": "disintegration",
    "disintegration_time": "disintegration",
    "disintegration_min": "disintegration",
    "dt": "disintegration",
    "impurities": "impurities",
    "total_impurities": "impurities",
    "tested_date": "tested_date",
    "test_date": "tested_date",
    "date": "tested_date",
    "notes": "notes",
    "remarks": "notes",
    "comment": "notes",
    "comments": "notes",
}

REQUIRED_COLUMNS = {"batch_id", "storage_condition", "time_point_month"}


def _normalize_header(col: str) -> str:
    clean = str(col).strip().lower()
    clean = re.sub(r"\([^)]*\)", "", clean)  # drop units like (%) or (min)
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return COLUMN_ALIASES.get(clean, clean)


def _normalize_condition(cond: Any) -> str:
    s = str(cond).strip()
    s_low = s.lower().replace(" ", "")
    if "40" in s_low and "75" in s_low:
        return "40°C / 75% RH"
    if "30" in s_low and "75" in s_low:
        return "30°C / 75% RH"
    if "30" in s_low and "65" in s_low:
        return "30°C / 65% RH"
    if "25" in s_low and "60" in s_low:
        return "25°C / 60% RH"
    return s


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    s = str(val).strip().replace("%", "").replace(",", "")
    if s == "" or s.lower() in {"na", "n/a", "nd", "-", "none", "null"}:
        return None
    return float(s)


def _safe_date(val: Any) -> Optional[date]:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    if isinstance(val, date):
        return val
    try:
        return pd.to_datetime(val).date()
    except Exception:
        return None


def parse_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read CSV or Excel bytes into a header-normalized DataFrame."""
    name = filename.lower()
    bio = io.BytesIO(file_bytes)
    if name.endswith(".csv"):
        df = pd.read_csv(bio)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(bio)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv, .xlsx, or .xls file.")

    df.columns = [_normalize_header(c) for c in df.columns]
    # Remove completely empty rows
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def preview_validation(
    db: Session,
    df: pd.DataFrame,
    default_product_id: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate parsed rows against the target product specs without writing to DB."""
    errors: list[str] = []
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        errors.append(
            f"Missing required column(s): {', '.join(sorted(missing))}. "
            "Required columns are batch_id, storage_condition, time_point_month."
        )
        return df, errors

    spec_map = get_product_spec_map(db, default_product_id)
    preview = df.copy()
    statuses: list[str] = []
    issues_col: list[str] = []

    for idx, row in preview.iterrows():
        row_issues: list[str] = []
        row_status = "PASS"

        if pd.isna(row.get("batch_id")) or str(row.get("batch_id")).strip() == "":
            row_issues.append("Empty batch_id")
            row_status = "ERROR"
        try:
            m = _safe_float(row.get("time_point_month"))
            if m is None or m < 0:
                row_issues.append("Invalid time_point_month")
                row_status = "ERROR"
        except ValueError:
            row_issues.append("Non-numeric time_point_month")
            row_status = "ERROR"

        if row_status != "ERROR":
            for test_name, meta in TEST_PARAMETERS.items():
                col = meta["column"]
                if col not in preview.columns:
                    continue
                try:
                    val = _safe_float(row.get(col))
                except ValueError:
                    row_issues.append(f"Non-numeric {col}")
                    row_status = "ERROR"
                    continue
                spec = spec_map.get(test_name)
                if spec and val is not None:
                    st, reason = check_value_against_spec(
                        val, spec["lower_limit"], spec["upper_limit"]
                    )
                    if st == "FAIL" and reason:
                        row_status = "FAIL (OOS)"
                        row_issues.append(f"{test_name}: {reason}")

        statuses.append(row_status)
        issues_col.append("; ".join(row_issues))

    preview.insert(0, "validation_status", statuses)
    preview.insert(1, "validation_notes", issues_col)
    return preview, errors


def ingest_dataframe(
    db: Session,
    df: pd.DataFrame,
    default_product_id: str,
    auto_create_batches: bool = True,
    upsert_existing: bool = True,
) -> UploadSummary:
    """Persist validated stability rows into SQLite with safe upsert handling."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        return UploadSummary(
            total_rows=len(df),
            inserted=0,
            updated=0,
            skipped=len(df),
            errors=[f"Missing required column(s): {', '.join(sorted(missing))}"],
        )

    product = db.get(Product, default_product_id)
    if product is None:
        return UploadSummary(
            total_rows=len(df),
            inserted=0,
            updated=0,
            skipped=len(df),
            errors=[f"Product '{default_product_id}' not found in Product Master."],
        )

    spec_map = get_product_spec_map(db, default_product_id)
    inserted = 0
    updated = 0
    skipped = 0
    oos_count = 0
    created_batches: list[str] = []
    errors: list[str] = []

    for idx, row in df.iterrows():
        row_num = idx + 2  # Excel/CSV 1-based + header
        try:
            batch_id = str(row.get("batch_id", "")).strip()
            if not batch_id or batch_id.lower() == "nan":
                raise ValueError("Missing batch_id")

            # Optional per-row product_id check
            row_prod_id = str(row.get("product_id", "")).strip() if "product_id" in df.columns else ""
            target_prod_id = (
                row_prod_id
                if row_prod_id and row_prod_id.lower() != "nan"
                else default_product_id
            )
            target_prod = db.get(Product, target_prod_id)
            if target_prod is None:
                raise ValueError(f"Product '{target_prod_id}' does not exist in Product Master")

            condition = _normalize_condition(row.get("storage_condition", ""))
            if not condition or condition.lower() == "nan":
                raise ValueError("Missing storage_condition")

            month = _safe_float(row.get("time_point_month"))
            if month is None or month < 0:
                raise ValueError("Invalid time_point_month")

            batch = db.get(Batch, batch_id)
            if batch is None:
                if not auto_create_batches:
                    raise ValueError(f"Batch '{batch_id}' not found in Batch Master")
                mfg = date.today() - timedelta(days=int(month * 30.4))
                exp = mfg + timedelta(days=int(target_prod.shelf_life_months * 30.4))
                batch = Batch(
                    batch_id=batch_id,
                    product_id=target_prod.product_id,
                    manufacturing_date=mfg,
                    expiry_date=exp,
                    packaging_type=target_prod.packaging_type,
                    batch_size="Uploaded Batch",
                    notes="Auto-created via CSV/Excel stability upload",
                )
                db.add(batch)
                db.flush()
                created_batches.append(batch_id)
            elif batch.product_id != target_prod.product_id:
                raise ValueError(
                    f"Batch '{batch_id}' belongs to product '{batch.product_id}', not '{target_prod.product_id}'"
                )

            payload = {
                "assay": _safe_float(row.get("assay")) if "assay" in df.columns else None,
                "dissolution": _safe_float(row.get("dissolution")) if "dissolution" in df.columns else None,
                "hardness": _safe_float(row.get("hardness")) if "hardness" in df.columns else None,
                "friability": _safe_float(row.get("friability")) if "friability" in df.columns else None,
                "disintegration": (
                    _safe_float(row.get("disintegration")) if "disintegration" in df.columns else None
                ),
                "impurities": _safe_float(row.get("impurities")) if "impurities" in df.columns else None,
                "tested_date": _safe_date(row.get("tested_date")) if "tested_date" in df.columns else None,
                "notes": (
                    str(row.get("notes")).strip()
                    if "notes" in df.columns and pd.notna(row.get("notes"))
                    else None
                ),
            }

            # Check OOS count against target product specs
            target_specs = spec_map if target_prod_id == default_product_id else get_product_spec_map(db, target_prod_id)
            row_oos = False
            for test_name, meta in TEST_PARAMETERS.items():
                sp = target_specs.get(test_name)
                if sp:
                    st, _ = check_value_against_spec(
                        payload[meta["column"]], sp["lower_limit"], sp["upper_limit"]
                    )
                    if st == "FAIL":
                        row_oos = True
            if row_oos:
                oos_count += 1

            existing = db.scalar(
                select(StabilityResult).where(
                    StabilityResult.batch_id == batch_id,
                    StabilityResult.storage_condition == condition,
                    StabilityResult.time_point_month == month,
                )
            )
            if existing is not None:
                if upsert_existing:
                    for key, val in payload.items():
                        if val is not None:
                            setattr(existing, key, val)
                    updated += 1
                else:
                    skipped += 1
            else:
                db.add(
                    StabilityResult(
                        batch_id=batch_id,
                        storage_condition=condition,
                        time_point_month=month,
                        **payload,
                    )
                )
                inserted += 1

        except Exception as exc:
            skipped += 1
            errors.append(f"Row {row_num}: {exc}")

    db.commit()
    return UploadSummary(
        total_rows=len(df),
        inserted=inserted,
        updated=updated,
        skipped=skipped,
        created_batches=created_batches,
        errors=errors,
        oos_count=oos_count,
    )


def build_template_bytes(product_id: str, fmt: str = "csv") -> bytes:
    """Generate a ready-to-fill CSV or Excel template with example stability rows."""
    sample_rows = [
        {
            "product_id": product_id,
            "batch_id": f"{product_id}-NEW01",
            "storage_condition": "30°C / 75% RH",
            "time_point_month": 0,
            "assay": 99.8,
            "dissolution": 94.2,
            "hardness": 6.4,
            "friability": 0.28,
            "disintegration": 5.5,
            "tested_date": "2026-01-15",
            "notes": "Initial release testing",
        },
        {
            "product_id": product_id,
            "batch_id": f"{product_id}-NEW01",
            "storage_condition": "30°C / 75% RH",
            "time_point_month": 3,
            "assay": 99.3,
            "dissolution": 93.1,
            "hardness": 6.5,
            "friability": 0.31,
            "disintegration": 5.9,
            "tested_date": "2026-04-15",
            "notes": "3-month pull",
        },
        {
            "product_id": product_id,
            "batch_id": f"{product_id}-NEW01",
            "storage_condition": "30°C / 75% RH",
            "time_point_month": 6,
            "assay": 98.7,
            "dissolution": 91.8,
            "hardness": 6.7,
            "friability": 0.34,
            "disintegration": 6.4,
            "tested_date": "2026-07-15",
            "notes": "6-month pull",
        },
        {
            "product_id": product_id,
            "batch_id": f"{product_id}-NEW01",
            "storage_condition": "30°C / 75% RH",
            "time_point_month": 12,
            "assay": 97.6,
            "dissolution": 89.5,
            "hardness": 6.9,
            "friability": 0.39,
            "disintegration": 7.1,
            "tested_date": "2027-01-15",
            "notes": "12-month pull",
        },
    ]
    df = pd.DataFrame(sample_rows)
    if fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="StabilityResults")
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")
