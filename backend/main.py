"""FastAPI REST API for the Pharmaceutical Stability Monitoring & Prediction System.

Run independently with:
    uvicorn backend.main:app --reload
Interactive Swagger docs available at:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import SessionLocal, get_db, init_db
from backend.ml_engine import predict_stability
from backend.models import Batch, Product, Specification, StabilityResult
from backend.schemas import (
    BatchCreate,
    BatchOut,
    PredictionRequest,
    ProductCreate,
    ProductOut,
    StabilityResultCreate,
    StabilityResultOut,
    UploadSummary,
)
from backend.seed import seed_database
from backend.upload_service import build_template_bytes, ingest_dataframe, parse_uploaded_file
from backend.validation import get_system_overview, load_validated_dataframe


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as db:
        seed_database(db, force=False)
    yield


app = FastAPI(
    title="PharmaStability AI API",
    description=(
        "REST API for pharmaceutical tablet stability studies, product-specific specification "
        "validation, Out-of-Trend (OOT) detection, and per-product AI shelf-life prediction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "PharmaStability AI"}


@app.get("/api/overview")
def overview(db: Session = Depends(get_db)):
    return get_system_overview(db)


# ------------------------------------------------------------------
# Product & Specification Master
# ------------------------------------------------------------------
@app.get("/api/products", response_model=list[ProductOut])
def list_products(db: Session = Depends(get_db)):
    return db.scalars(select(Product).order_by(Product.product_id)).all()


@app.get("/api/products/{product_id}", response_model=ProductOut)
def get_product(product_id: str, db: Session = Depends(get_db)):
    prod = db.get(Product, product_id)
    if not prod:
        raise HTTPException(status_code=404, detail="Product not found")
    return prod


@app.post("/api/products", response_model=ProductOut, status_code=201)
def create_product(payload: ProductCreate, db: Session = Depends(get_db)):
    if db.get(Product, payload.product_id):
        raise HTTPException(status_code=409, detail="Product ID already exists")
    prod = Product(
        product_id=payload.product_id,
        product_name=payload.product_name,
        strength=payload.strength,
        dosage_form=payload.dosage_form,
        packaging_type=payload.packaging_type,
        shelf_life_months=payload.shelf_life_months,
        long_term_condition=payload.long_term_condition,
        accelerated_condition=payload.accelerated_condition,
        description=payload.description,
    )
    db.add(prod)
    for spec in payload.specifications:
        db.add(Specification(product_id=payload.product_id, **spec.model_dump()))
    db.commit()
    db.refresh(prod)
    return prod


@app.delete("/api/products/{product_id}")
def delete_product(product_id: str, db: Session = Depends(get_db)):
    prod = db.get(Product, product_id)
    if not prod:
        raise HTTPException(status_code=404, detail="Product not found")
    db.delete(prod)
    db.commit()
    return {"deleted": product_id}


# ------------------------------------------------------------------
# Batch Master
# ------------------------------------------------------------------
@app.get("/api/batches", response_model=list[BatchOut])
def list_batches(product_id: Optional[str] = Query(None), db: Session = Depends(get_db)):
    stmt = select(Batch).order_by(Batch.batch_id)
    if product_id:
        stmt = stmt.where(Batch.product_id == product_id)
    return db.scalars(stmt).all()


@app.post("/api/batches", response_model=BatchOut, status_code=201)
def create_batch(payload: BatchCreate, db: Session = Depends(get_db)):
    if not db.get(Product, payload.product_id):
        raise HTTPException(status_code=404, detail="Product not found")
    if db.get(Batch, payload.batch_id):
        raise HTTPException(status_code=409, detail="Batch ID already exists")
    batch = Batch(**payload.model_dump())
    db.add(batch)
    db.commit()
    db.refresh(batch)
    return batch


# ------------------------------------------------------------------
# Stability Results & Validation
# ------------------------------------------------------------------
@app.get("/api/products/{product_id}/results")
def get_validated_results(
    product_id: str,
    storage_condition: Optional[str] = Query(None),
    batch_id: Optional[list[str]] = Query(None),
    db: Session = Depends(get_db),
):
    if not db.get(Product, product_id):
        raise HTTPException(status_code=404, detail="Product not found")
    df, spec_map = load_validated_dataframe(
        db,
        product_id=product_id,
        batch_ids=batch_id,
        storage_condition=storage_condition,
    )
    records = df.where(df.notna(), None).to_dict(orient="records") if not df.empty else []
    # Convert date objects to ISO strings cleanly
    for rec in records:
        for k, v in list(rec.items()):
            if hasattr(v, "isoformat"):
                rec[k] = v.isoformat()
    return {"product_id": product_id, "specifications": spec_map, "results": records}


@app.post("/api/results", response_model=StabilityResultOut, status_code=201)
def create_result(payload: StabilityResultCreate, db: Session = Depends(get_db)):
    if not db.get(Batch, payload.batch_id):
        raise HTTPException(status_code=404, detail="Batch not found")
    existing = db.scalar(
        select(StabilityResult).where(
            StabilityResult.batch_id == payload.batch_id,
            StabilityResult.storage_condition == payload.storage_condition,
            StabilityResult.time_point_month == payload.time_point_month,
        )
    )
    if existing:
        for k, v in payload.model_dump(exclude_none=True).items():
            setattr(existing, k, v)
        db.commit()
        db.refresh(existing)
        return existing
    res = StabilityResult(**payload.model_dump())
    db.add(res)
    db.commit()
    db.refresh(res)
    return res


@app.post("/api/upload/{product_id}", response_model=UploadSummary)
async def upload_stability_file(
    product_id: str,
    file: UploadFile = File(...),
    auto_create_batches: bool = Query(True),
    db: Session = Depends(get_db),
):
    content = await file.read()
    try:
        df = parse_uploaded_file(content, file.filename or "upload.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return ingest_dataframe(db, df, default_product_id=product_id, auto_create_batches=auto_create_batches)


@app.get("/api/template/{product_id}")
def download_template(product_id: str, fmt: str = Query("csv", pattern="^(csv|xlsx)$")):
    data = build_template_bytes(product_id, fmt=fmt)
    media = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        if fmt == "xlsx"
        else "text/csv"
    )
    return Response(
        content=data,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{product_id}_stability_template.{fmt}"'},
    )


# ------------------------------------------------------------------
# AI / ML Stability Prediction
# ------------------------------------------------------------------
@app.post("/api/predict")
def run_prediction(payload: PredictionRequest, db: Session = Depends(get_db)):
    manual = [p.model_dump() for p in payload.manual_points] if payload.manual_points else None
    result = predict_stability(
        db=db,
        product_id=payload.product_id,
        storage_condition=payload.storage_condition,
        batch_id=payload.batch_id,
        manual_points=manual,
        horizon_months=payload.horizon_months,
        model_type=payload.model_type,
    )
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Prediction failed"))
    return result
