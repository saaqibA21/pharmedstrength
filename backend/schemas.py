"""Pydantic v2 schemas for API requests, responses, and shared data contracts."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# Standard test metadata used across UI, validation, and ML
TEST_PARAMETERS: dict[str, dict[str, Any]] = {
    "Assay": {
        "column": "assay",
        "label": "Assay (%)",
        "unit": "%",
        "direction": "higher_better",
        "oot_step_threshold": 2.0,
    },
    "Dissolution": {
        "column": "dissolution",
        "label": "Dissolution (%)",
        "unit": "%",
        "direction": "higher_better",
        "oot_step_threshold": 5.0,
    },
    "Hardness": {
        "column": "hardness",
        "label": "Hardness (kg/cm²)",
        "unit": "kg/cm²",
        "direction": "range",
        "oot_step_threshold": 1.2,
    },
    "Friability": {
        "column": "friability",
        "label": "Friability (%)",
        "unit": "%",
        "direction": "lower_better",
        "oot_step_threshold": 0.25,
    },
    "Disintegration": {
        "column": "disintegration",
        "label": "Disintegration (min)",
        "unit": "min",
        "direction": "lower_better",
        "oot_step_threshold": 3.0,
    },
    "Impurities": {
        "column": "impurities",
        "label": "Total Impurities (%)",
        "unit": "%",
        "direction": "lower_better",
        "oot_step_threshold": 0.35,
    },
}

DEFAULT_STORAGE_CONDITIONS = [
    "30°C / 75% RH",
    "40°C / 75% RH",
]


class SpecificationBase(BaseModel):
    test_name: str = Field(..., max_length=60)
    lower_limit: Optional[float] = None
    upper_limit: Optional[float] = None
    unit: str = Field("%", max_length=30)


class SpecificationCreate(SpecificationBase):
    pass


class SpecificationOut(SpecificationBase):
    spec_id: int
    product_id: str

    model_config = ConfigDict(from_attributes=True)


class ProductBase(BaseModel):
    product_id: str = Field(..., min_length=2, max_length=50)
    product_name: str = Field(..., min_length=2, max_length=150)
    strength: str = Field(..., min_length=1, max_length=50)
    dosage_form: str = Field("Tablet", max_length=50)
    packaging_type: str = Field("PVC/Alu Blister", max_length=100)
    shelf_life_months: int = Field(24, ge=3, le=120)
    long_term_condition: str = Field("30°C / 75% RH", max_length=50)
    accelerated_condition: str = Field("40°C / 75% RH", max_length=50)
    description: Optional[str] = None


class ProductCreate(ProductBase):
    specifications: list[SpecificationCreate] = Field(default_factory=list)


class ProductOut(ProductBase):
    created_at: Optional[datetime] = None
    specifications: list[SpecificationOut] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class BatchBase(BaseModel):
    batch_id: str = Field(..., min_length=2, max_length=60)
    product_id: str = Field(..., min_length=2, max_length=50)
    manufacturing_date: date
    expiry_date: date
    batch_size: Optional[str] = None
    packaging_type: str = Field("PVC/Alu Blister", max_length=100)
    notes: Optional[str] = None


class BatchCreate(BatchBase):
    pass


class BatchOut(BatchBase):
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class StabilityResultBase(BaseModel):
    batch_id: str = Field(..., min_length=2, max_length=60)
    storage_condition: str = Field(..., max_length=50)
    time_point_month: float = Field(..., ge=0, le=120)
    assay: Optional[float] = Field(None, ge=0, le=150)
    dissolution: Optional[float] = Field(None, ge=0, le=120)
    hardness: Optional[float] = Field(None, ge=0, le=50)
    friability: Optional[float] = Field(None, ge=0, le=100)
    disintegration: Optional[float] = Field(None, ge=0, le=240)
    impurities: Optional[float] = Field(None, ge=0, le=100)
    tested_date: Optional[date] = None
    notes: Optional[str] = None


class StabilityResultCreate(StabilityResultBase):
    pass


class StabilityResultOut(StabilityResultBase):
    result_id: int

    model_config = ConfigDict(from_attributes=True)


class ManualTimePointInput(BaseModel):
    time_point_month: float = Field(..., ge=0, le=120)
    assay: Optional[float] = None
    dissolution: Optional[float] = None
    hardness: Optional[float] = None
    friability: Optional[float] = None
    disintegration: Optional[float] = None


class PredictionRequest(BaseModel):
    product_id: str
    storage_condition: str = "30°C / 75% RH"
    batch_id: Optional[str] = None
    manual_points: Optional[list[ManualTimePointInput]] = None
    horizon_months: list[int] = Field(default_factory=lambda: [18, 24, 30, 36])
    model_type: Literal["auto", "linear", "ridge_poly", "random_forest"] = "auto"


class UploadSummary(BaseModel):
    total_rows: int
    inserted: int
    updated: int
    skipped: int
    created_batches: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    oos_count: int = 0
    oot_count: int = 0
