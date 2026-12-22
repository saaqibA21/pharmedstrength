"""Realistic synthetic seed data generator for the B.Pharm Stability Project.

Creates three tablet products with product-specific approved specifications,
multi-batch historical stability data (0–24 months under 30°C/75% RH and
40°C/75% RH), realistic OOT/OOS scenarios, and active 6–12 month batches ready
for AI shelf-life prediction.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Batch, Product, Specification, StabilityResult


def _add_months(start: date, months: float) -> date:
    return start + timedelta(days=int(round(months * 30.4375)))


def _generate_batch_results(
    rng: np.random.Generator,
    batch_id: str,
    mfg_date: date,
    condition: str,
    months: list[int],
    assay0: float,
    assay_slope: float,
    diss0: float,
    diss_slope: float,
    hard0: float,
    hard_slope: float,
    fria0: float,
    fria_slope: float,
    dt0: float,
    dt_slope: float,
    noise_scale: float = 1.0,
    oot_inject: dict | None = None,
) -> list[StabilityResult]:
    results: list[StabilityResult] = []
    for m in months:
        a = assay0 + assay_slope * m + rng.normal(0, 0.16 * noise_scale)
        d = diss0 + diss_slope * m + rng.normal(0, 0.45 * noise_scale)
        h = hard0 + hard_slope * m + rng.normal(0, 0.12 * noise_scale)
        f = max(0.05, fria0 + fria_slope * m + rng.normal(0, 0.02 * noise_scale))
        dt = max(1.0, dt0 + dt_slope * m + rng.normal(0, 0.25 * noise_scale))
        imp_slope = max(0.008, abs(assay_slope) * 0.22)
        imp = max(0.04, 0.12 + imp_slope * m + rng.normal(0, 0.015 * noise_scale))
        note = "Initial release testing" if m == 0 else f"{m}-month scheduled pull"

        if oot_inject and m in oot_inject:
            inj = oot_inject[m]
            a = inj.get("assay", a)
            d = inj.get("dissolution", d)
            h = inj.get("hardness", h)
            f = inj.get("friability", f)
            dt = inj.get("disintegration", dt)
            imp = inj.get("impurities", imp)
            note = inj.get("note", note)

        results.append(
            StabilityResult(
                batch_id=batch_id,
                storage_condition=condition,
                time_point_month=float(m),
                assay=round(float(a), 2),
                dissolution=round(min(100.0, float(d)), 2),
                hardness=round(float(h), 2),
                friability=round(float(f), 2),
                disintegration=round(float(dt), 2),
                impurities=round(float(imp), 2),
                tested_date=_add_months(mfg_date, m),
                notes=note,
            )
        )
    return results


def seed_database(db: Session, force: bool = False) -> bool:
    """Seed the database if empty (or reset and re-seed when force=True).

    Returns True if seeding was performed, False if skipped.
    """
    existing = db.scalars(select(Product).limit(1)).first()
    if existing and not force:
        return False

    if force:
        db.query(StabilityResult).delete()
        db.query(Batch).delete()
        db.query(Specification).delete()
        db.query(Product).delete()
        db.commit()

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # PRODUCT 1: Paracetamol 500 mg Tablet
    # ------------------------------------------------------------------
    pcm = Product(
        product_id="PCM-500",
        product_name="Paracetamol",
        strength="500 mg",
        dosage_form="Tablet",
        packaging_type="PVC/Alu Blister",
        shelf_life_months=36,
        long_term_condition="30°C / 75% RH",
        accelerated_condition="40°C / 75% RH",
        description="Uncoated immediate-release analgesic/antipyretic tablet (wide assay spec 95–105%).",
    )
    db.add(pcm)
    db.add_all(
        [
            Specification(product_id="PCM-500", test_name="Assay", lower_limit=95.0, upper_limit=105.0, unit="%"),
            Specification(product_id="PCM-500", test_name="Dissolution", lower_limit=80.0, upper_limit=100.0, unit="%"),
            Specification(product_id="PCM-500", test_name="Hardness", lower_limit=5.0, upper_limit=8.0, unit="kg/cm²"),
            Specification(product_id="PCM-500", test_name="Friability", lower_limit=0.0, upper_limit=1.0, unit="%"),
            Specification(product_id="PCM-500", test_name="Disintegration", lower_limit=0.0, upper_limit=15.0, unit="min"),
            Specification(product_id="PCM-500", test_name="Impurities", lower_limit=0.0, upper_limit=1.0, unit="%"),
        ]
    )

    pcm_batches = [
        ("PCM-2401", date(2024, 1, 10), [0, 3, 6, 9, 12, 18, 24], 99.9, -0.075, -0.19, 95.1, -0.22, -0.45, 6.2, 0.025, 0.25, 0.008, 5.2, 0.09, None, None, "Baseline reference batch"),
        ("PCM-2402", date(2024, 3, 15), [0, 3, 6, 9, 12, 18, 24], 100.2, -0.082, -0.21, 94.6, -0.25, -0.49, 6.4, 0.028, 0.28, 0.009, 5.6, 0.10, None, None, "Commercial validation lot 2"),
        ("PCM-2403", date(2024, 6, 5), [0, 3, 6, 9, 12, 18, 24], 99.6, -0.070, -0.17, 95.6, -0.20, -0.40, 6.1, 0.022, 0.24, 0.007, 5.0, 0.08, None, None, "Commercial validation lot 3"),
        (
            "PCM-2404",
            date(2024, 9, 12),
            [0, 3, 6, 9, 12, 18, 24],
            99.8,
            -0.115,
            -0.29,
            94.2,
            -0.38,
            -0.68,
            6.5,
            0.045,
            0.31,
            0.014,
            5.8,
            0.16,
            {12: {"assay": 96.3, "dissolution": 84.5, "note": "Investigated OOT sudden dip after humid season excursion"}},
            {6: {"assay": 95.6, "dissolution": 83.2, "note": "Accelerated blister seal check flagged"}},
            "Moisture-stressed historical batch (OOT example)",
        ),
        (
            "PCM-2501",
            date(2025, 11, 1),
            [0, 3, 6, 9, 12],
            99.7,
            -0.088,
            -0.22,
            94.8,
            -0.26,
            -0.52,
            6.3,
            0.030,
            0.27,
            0.010,
            5.4,
            0.11,
            None,
            None,
            "Active ongoing batch (12 months available — ready for 24m/30m/36m forecast)",
        ),
    ]

    for (
        bid, mfg, months, a0, a_lt, a_ac, d0, d_lt, d_ac, h0, h_lt, f0, f_lt, dt0, dt_lt, oot_lt, oot_ac, notes
    ) in pcm_batches:
        db.add(
            Batch(
                batch_id=bid,
                product_id="PCM-500",
                manufacturing_date=mfg,
                expiry_date=_add_months(mfg, 36),
                batch_size="500,000 tablets",
                packaging_type="PVC/Alu Blister",
                notes=notes,
            )
        )
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "30°C / 75% RH", months, a0, a_lt, d0, d_lt, h0, h_lt, f0, f_lt, dt0, dt_lt, 1.0, oot_lt
            )
        )
        acc_months = [m for m in months if m <= 12]
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "40°C / 75% RH", acc_months, a0, a_ac, d0, d_ac, h0, h_lt * 1.9, f0, f_lt * 1.8, dt0, dt_lt * 1.9, 1.15, oot_ac
            )
        )

    # ------------------------------------------------------------------
    # PRODUCT 2: Metformin 500 mg Tablet (narrow Assay 98–102%)
    # ------------------------------------------------------------------
    met = Product(
        product_id="MET-500",
        product_name="Metformin",
        strength="500 mg",
        dosage_form="Tablet",
        packaging_type="Alu-Alu Blister",
        shelf_life_months=24,
        long_term_condition="30°C / 75% RH",
        accelerated_condition="40°C / 75% RH",
        description="Film-coated immediate-release antidiabetic tablet with tight Assay spec (98–102%) and high Dissolution floor (≥85%).",
    )
    db.add(met)
    db.add_all(
        [
            Specification(product_id="MET-500", test_name="Assay", lower_limit=98.0, upper_limit=102.0, unit="%"),
            Specification(product_id="MET-500", test_name="Dissolution", lower_limit=85.0, upper_limit=100.0, unit="%"),
            Specification(product_id="MET-500", test_name="Hardness", lower_limit=8.0, upper_limit=12.0, unit="kg/cm²"),
            Specification(product_id="MET-500", test_name="Friability", lower_limit=0.0, upper_limit=0.8, unit="%"),
            Specification(product_id="MET-500", test_name="Disintegration", lower_limit=0.0, upper_limit=15.0, unit="min"),
            Specification(product_id="MET-500", test_name="Impurities", lower_limit=0.0, upper_limit=1.0, unit="%"),
        ]
    )

    met_batches = [
        ("MET-2401", date(2024, 2, 1), [0, 3, 6, 9, 12, 18, 24], 100.4, -0.055, -0.14, 94.5, -0.22, -0.52, 9.6, 0.035, 0.22, 0.008, 6.8, 0.12, None, None, "Stable reference batch"),
        ("MET-2402", date(2024, 5, 10), [0, 3, 6, 9, 12, 18, 24], 100.1, -0.062, -0.16, 93.8, -0.26, -0.58, 9.8, 0.042, 0.25, 0.010, 7.1, 0.14, None, None, "Commercial lot 2"),
        (
            "MET-2403",
            date(2024, 8, 20),
            [0, 3, 6, 9, 12, 18, 24],
            99.9,
            -0.095,
            -0.25,
            92.8,
            -0.41,
            -0.88,
            10.2,
            0.075,
            0.29,
            0.016,
            7.6,
            0.25,
            {24: {"assay": 97.6, "dissolution": 82.9, "hardness": 12.1, "note": "OOS at 24m: Assay & Dissolution below spec; tablet hardening noted"}},
            {6: {"assay": 98.2, "dissolution": 86.0, "note": "Approaching limit under accelerated stress"}},
            "Historical OOS batch demonstrating narrow-spec risk & post-compression hardening",
        ),
        ("MET-2404", date(2024, 11, 5), [0, 3, 6, 9, 12, 18, 24], 100.6, -0.052, -0.13, 94.9, -0.21, -0.48, 9.4, 0.032, 0.21, 0.007, 6.5, 0.11, None, None, "Upgraded Alu-Alu lot (best performer)"),
        (
            "MET-2501",
            date(2025, 10, 15),
            [0, 3, 6, 12],
            100.0,
            -0.105,
            -0.28,
            93.4,
            -0.38,
            -0.80,
            10.0,
            0.068,
            0.26,
            0.014,
            7.2,
            0.22,
            None,
            None,
            "Active ongoing batch (12 months available — elevated degradation rate, Medium/High risk)",
        ),
    ]

    for (
        bid, mfg, months, a0, a_lt, a_ac, d0, d_lt, d_ac, h0, h_lt, f0, f_lt, dt0, dt_lt, oot_lt, oot_ac, notes
    ) in met_batches:
        db.add(
            Batch(
                batch_id=bid,
                product_id="MET-500",
                manufacturing_date=mfg,
                expiry_date=_add_months(mfg, 24),
                batch_size="350,000 tablets",
                packaging_type="Alu-Alu Blister",
                notes=notes,
            )
        )
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "30°C / 75% RH", months, a0, a_lt, d0, d_lt, h0, h_lt, f0, f_lt, dt0, dt_lt, 0.85, oot_lt
            )
        )
        acc_months = [m for m in months if m <= 6]
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "40°C / 75% RH", acc_months, a0, a_ac, d0, d_ac, h0, h_lt * 2.0, f0, f_lt * 1.9, dt0, dt_lt * 2.0, 0.95, oot_ac
            )
        )

    # ------------------------------------------------------------------
    # PRODUCT 3: Atorvastatin 10 mg Tablet (moisture/oxidation sensitive)
    # ------------------------------------------------------------------
    atr = Product(
        product_id="ATR-10",
        product_name="Atorvastatin",
        strength="10 mg",
        dosage_form="Tablet",
        packaging_type="HDPE Bottle w/ Desiccant",
        shelf_life_months=24,
        long_term_condition="30°C / 75% RH",
        accelerated_condition="40°C / 75% RH",
        description="Moisture- and heat-sensitive lipid-lowering film-coated tablet stabilized in HDPE with desiccant.",
    )
    db.add(atr)
    db.add_all(
        [
            Specification(product_id="ATR-10", test_name="Assay", lower_limit=95.0, upper_limit=105.0, unit="%"),
            Specification(product_id="ATR-10", test_name="Dissolution", lower_limit=80.0, upper_limit=100.0, unit="%"),
            Specification(product_id="ATR-10", test_name="Hardness", lower_limit=4.0, upper_limit=7.0, unit="kg/cm²"),
            Specification(product_id="ATR-10", test_name="Friability", lower_limit=0.0, upper_limit=1.0, unit="%"),
            Specification(product_id="ATR-10", test_name="Disintegration", lower_limit=0.0, upper_limit=10.0, unit="min"),
            Specification(product_id="ATR-10", test_name="Impurities", lower_limit=0.0, upper_limit=1.5, unit="%"),
        ]
    )

    atr_batches = [
        ("ATR-2401", date(2024, 4, 1), [0, 3, 6, 9, 12, 18, 24], 99.8, -0.13, -0.34, 92.6, -0.32, -0.70, 5.4, 0.020, 0.29, 0.012, 4.2, 0.11, None, None, "Historical lot 1"),
        ("ATR-2402", date(2024, 7, 15), [0, 3, 6, 9, 12, 18, 24], 100.0, -0.145, -0.38, 92.1, -0.36, -0.78, 5.6, 0.025, 0.31, 0.014, 4.5, 0.13, None, None, "Historical lot 2"),
        ("ATR-2403", date(2024, 10, 20), [0, 3, 6, 9, 12, 18, 24], 99.5, -0.125, -0.32, 93.0, -0.29, -0.66, 5.3, 0.018, 0.27, 0.011, 4.1, 0.10, None, None, "Historical lot 3"),
        (
            "ATR-2501",
            date(2026, 4, 1),
            [0, 3, 6],
            99.4,
            -0.23,
            -0.55,
            91.5,
            -0.58,
            -1.15,
            5.5,
            0.040,
            0.33,
            0.022,
            4.6,
            0.20,
            None,
            None,
            "Active 6-month batch (demonstrates early prediction & High-risk oxidation/moisture alert)",
        ),
    ]

    for (
        bid, mfg, months, a0, a_lt, a_ac, d0, d_lt, d_ac, h0, h_lt, f0, f_lt, dt0, dt_lt, oot_lt, oot_ac, notes
    ) in atr_batches:
        db.add(
            Batch(
                batch_id=bid,
                product_id="ATR-10",
                manufacturing_date=mfg,
                expiry_date=_add_months(mfg, 24),
                batch_size="250,000 tablets",
                packaging_type="HDPE Bottle w/ Desiccant",
                notes=notes,
            )
        )
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "30°C / 75% RH", months, a0, a_lt, d0, d_lt, h0, h_lt, f0, f_lt, dt0, dt_lt, 1.0, oot_lt
            )
        )
        acc_months = [m for m in months if m <= 6]
        db.add_all(
            _generate_batch_results(
                rng, bid, mfg, "40°C / 75% RH", acc_months, a0, a_ac, d0, d_ac, h0, h_lt * 2.1, f0, f_lt * 2.0, dt0, dt_lt * 2.1, 1.1, oot_ac
            )
        )

    db.commit()
    return True
