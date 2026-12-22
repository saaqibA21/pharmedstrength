"""SQLAlchemy ORM models for pharmaceutical stability monitoring.

Tables:
1. products (Product Master)
2. specifications (Specification Master)
3. batches (Batch Master)
4. stability_results (Stability Results)

Designed for Tablet products in Version 1, with `dosage_form` and optional
parameter columns ready for future dosage forms (syrups, injections, etc.)
and impurity profiling.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Product(Base):
    """Product Master: identity, packaging, shelf life, and ICH storage conditions."""

    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String(50), primary_key=True, index=True)
    product_name: Mapped[str] = mapped_column(String(150), nullable=False, index=True)
    strength: Mapped[str] = mapped_column(String(50), nullable=False)
    dosage_form: Mapped[str] = mapped_column(String(50), nullable=False, default="Tablet")
    packaging_type: Mapped[str] = mapped_column(String(100), nullable=False, default="PVC/Alu Blister")
    shelf_life_months: Mapped[int] = mapped_column(Integer, nullable=False, default=24)
    long_term_condition: Mapped[str] = mapped_column(
        String(50), nullable=False, default="30°C / 75% RH"
    )
    accelerated_condition: Mapped[str] = mapped_column(
        String(50), nullable=False, default="40°C / 75% RH"
    )
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    specifications: Mapped[list["Specification"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        order_by="Specification.test_name",
    )
    batches: Mapped[list["Batch"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        order_by="Batch.manufacturing_date",
    )

    @property
    def display_name(self) -> str:
        return f"{self.product_name} {self.strength} ({self.dosage_form})"


class Specification(Base):
    """Specification Master: product-specific approved acceptance limits."""

    __tablename__ = "specifications"
    __table_args__ = (
        UniqueConstraint("product_id", "test_name", name="uq_product_test_spec"),
    )

    spec_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey("products.product_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    test_name: Mapped[str] = mapped_column(String(60), nullable=False)
    lower_limit: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    upper_limit: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    unit: Mapped[str] = mapped_column(String(30), nullable=False, default="%")

    product: Mapped["Product"] = relationship(back_populates="specifications")


class Batch(Base):
    """Batch Master: manufactured production or exhibit stability batches."""

    __tablename__ = "batches"

    batch_id: Mapped[str] = mapped_column(String(60), primary_key=True, index=True)
    product_id: Mapped[str] = mapped_column(
        String(50),
        ForeignKey("products.product_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    manufacturing_date: Mapped[date] = mapped_column(Date, nullable=False)
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False)
    batch_size: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    packaging_type: Mapped[str] = mapped_column(String(100), nullable=False, default="PVC/Alu Blister")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    product: Mapped["Product"] = relationship(back_populates="batches")
    stability_results: Mapped[list["StabilityResult"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
        order_by="(StabilityResult.storage_condition, StabilityResult.time_point_month)",
    )


class StabilityResult(Base):
    """Stability Results: actual QC measurements at each storage condition & time point."""

    __tablename__ = "stability_results"
    __table_args__ = (
        UniqueConstraint(
            "batch_id",
            "storage_condition",
            "time_point_month",
            name="uq_batch_condition_month",
        ),
    )

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(
        String(60),
        ForeignKey("batches.batch_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    storage_condition: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    time_point_month: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    assay: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    dissolution: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hardness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    friability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    disintegration: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    impurities: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # Phase 3 placeholder
    tested_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    batch: Mapped["Batch"] = relationship(back_populates="stability_results")
