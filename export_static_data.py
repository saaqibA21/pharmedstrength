"""Export the live SQLite stability database to docs/data.json for GitHub Pages.

Run whenever you update the database and want the static GitHub Pages edition
to reflect the latest products, specifications, batches, and stability results:
    python export_static_data.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from backend.database import SessionLocal, init_db
from backend.models import Batch, Product, Specification, StabilityResult
from backend.schemas import TEST_PARAMETERS

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
OUT_JSON = DOCS_DIR / "data.json"


def _iso(val) -> str | None:
    return val.isoformat() if val is not None else None


def main() -> None:
    init_db()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    with SessionLocal() as db:
        products = db.scalars(select(Product).order_by(Product.product_id)).all()
        specs = db.scalars(select(Specification).order_by(Specification.product_id, Specification.test_name)).all()
        batches = db.scalars(select(Batch).order_by(Batch.product_id, Batch.batch_id)).all()
        results = db.scalars(
            select(StabilityResult).order_by(
                StabilityResult.batch_id,
                StabilityResult.storage_condition,
                StabilityResult.time_point_month,
            )
        ).all()

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "test_parameters": TEST_PARAMETERS,
            "products": [
                {
                    "product_id": p.product_id,
                    "product_name": p.product_name,
                    "strength": p.strength,
                    "dosage_form": p.dosage_form,
                    "packaging_type": p.packaging_type,
                    "shelf_life_months": p.shelf_life_months,
                    "long_term_condition": p.long_term_condition,
                    "accelerated_condition": p.accelerated_condition,
                    "description": p.description,
                }
                for p in products
            ],
            "specifications": [
                {
                    "product_id": s.product_id,
                    "test_name": s.test_name,
                    "lower_limit": s.lower_limit,
                    "upper_limit": s.upper_limit,
                    "unit": s.unit,
                }
                for s in specs
            ],
            "batches": [
                {
                    "batch_id": b.batch_id,
                    "product_id": b.product_id,
                    "manufacturing_date": _iso(b.manufacturing_date),
                    "expiry_date": _iso(b.expiry_date),
                    "batch_size": b.batch_size,
                    "packaging_type": b.packaging_type,
                    "notes": b.notes,
                }
                for b in batches
            ],
            "results": [
                {
                    "batch_id": r.batch_id,
                    "storage_condition": r.storage_condition,
                    "time_point_month": r.time_point_month,
                    "assay": r.assay,
                    "dissolution": r.dissolution,
                    "hardness": r.hardness,
                    "friability": r.friability,
                    "disintegration": r.disintegration,
                    "impurities": r.impurities,
                    "tested_date": _iso(r.tested_date),
                    "notes": r.notes,
                }
                for r in results
            ],
        }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[OK] Exported {len(payload['products'])} products, "
        f"{len(payload['batches'])} batches, {len(payload['results'])} results -> {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
