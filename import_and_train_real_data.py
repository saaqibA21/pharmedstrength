"""Import verified open-access Europe PMC tablet stability datasets into SQLite,
export a clean cited CSV, and run real temporal backtesting (train 0-12m -> predict 18/24m).

Sources (all open-access via Europe PMC):
1. Panysheva O. (2026) Pharmaceutical Science Advances, PMC13185929, DOI: 10.1016/j.pscia.2026.100123
   URL: https://europepmc.org/article/PMC/13185929 (CC BY-NC-ND 4.0)
   -> Real 0, 3, 6, 9, 12, 18, 24-month long-term (25°C / 60% RH) stability table (Table 11)
      for Effervescent Tablets containing ASA 300 mg, Paracetamol 200 mg, and Ascorbic Acid 300 mg.
2. Jeon CW, Yoon JH, Kim JE. (2026) Pharmaceutics, PMC12944620, DOI: 10.3390/pharmaceutics18020264
   URL: https://europepmc.org/article/PMC/12944620 (CC BY 4.0)
   -> Real 0, 1, 3, 6-month long-term (25°C / 60% RH) & accelerated (40°C / 75% RH) data (Table 8)
      for Amiodarone HCl Test and Reference tablets (Assay + Total Impurities).
3. Song WY et al. (2025) Pharmaceutics, PMC12196470, DOI: 10.3390/pharmaceutics17060756
   URL: https://europepmc.org/article/PMC/12196470 (CC BY 4.0)
   -> Real 0, 3, 6-month accelerated (40°C / 75% RH) stability data (Table 6)
      for Miniaturized Fexofenadine HCl tablet (Assay 93-107%, Dissolution >=80%, Impurities <=0.5%).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from backend.database import SessionLocal, init_db
from backend.ml_engine import predict_stability
from backend.models import Batch, Product, Specification, StabilityResult
from backend.validation import get_system_overview


BASE_DIR = Path(__file__).resolve().parent
CSV_OUT = BASE_DIR / "sample_data" / "literature_real_stability_pmc.csv"


def _add_months(start: date, m: float) -> date:
    return start + timedelta(days=int(round(m * 30.4375)))


def build_literature_rows() -> tuple[list[dict], list[dict]]:
    """Exact published values extracted from PMC open-access JATS XML tables."""
    # Exact Table 11 (PMC13185929): 25°C / 60% RH, 0-24m, Alu-polymer/Alu blister
    # Spec ASA: 285-315 mg (95-105% of 300 mg)
    # Spec Paracetamol: 190-210 mg (95-105% of 200 mg)
    # Spec Ascorbic Acid: 285-315 mg (95-105% of 300 mg)
    # Spec Disintegration: <= 5 min (0m: 1 min 12 s = 1.20 min, 24m: 1 min 07 s = 1.12 min)
    months_24 = [0, 3, 6, 9, 12, 18, 24]
    asa_mg = [299, 298, 300, 297, 295, 294, 289]
    pcm_mg = [201, 205, 204, 202, 202, 198, 196]
    aa_mg = [304, 301, 300, 302, 306, 302, 299]
    tot_imp_eff = [0.11, 0.15, 0.19, 0.21, 0.25, 0.32, 0.47]
    dt_eff = {0: 1.20, 24: 1.12}

    products = [
        {
            "product_id": "LIT-ASA-300",
            "product_name": "Acetylsalicylic Acid (PMC13185929)",
            "strength": "300 mg",
            "dosage_form": "Effervescent Tablet",
            "packaging_type": "Alu-Polymer/Alu Blister",
            "shelf_life_months": 24,
            "long_term_condition": "25°C / 60% RH",
            "accelerated_condition": "40°C / 75% RH",
            "description": "REAL published stability data: Panysheva O. (2026), Pharm. Sci. Adv., PMC13185929, DOI:10.1016/j.pscia.2026.100123 (Table 11, CC BY-NC-ND 4.0).",
            "specs": [
                ("Assay", 95.0, 105.0, "%"),
                ("Disintegration", 0.0, 5.0, "min"),
                ("Impurities", 0.0, 2.0, "%"),
            ],
        },
        {
            "product_id": "LIT-PCM-200",
            "product_name": "Paracetamol (PMC13185929)",
            "strength": "200 mg",
            "dosage_form": "Effervescent Tablet",
            "packaging_type": "Alu-Polymer/Alu Blister",
            "shelf_life_months": 24,
            "long_term_condition": "25°C / 60% RH",
            "accelerated_condition": "40°C / 75% RH",
            "description": "REAL published stability data: Panysheva O. (2026), Pharm. Sci. Adv., PMC13185929, DOI:10.1016/j.pscia.2026.100123 (Table 11, CC BY-NC-ND 4.0).",
            "specs": [
                ("Assay", 95.0, 105.0, "%"),
                ("Disintegration", 0.0, 5.0, "min"),
                ("Impurities", 0.0, 2.0, "%"),
            ],
        },
        {
            "product_id": "LIT-AMI",
            "product_name": "Amiodarone HCl (PMC12944620)",
            "strength": "Tablet",
            "dosage_form": "Tablet",
            "packaging_type": "Closed Container",
            "shelf_life_months": 24,
            "long_term_condition": "25°C / 60% RH",
            "accelerated_condition": "40°C / 75% RH",
            "description": "REAL published stability data: Jeon CW et al. (2026), Pharmaceutics, PMC12944620, DOI:10.3390/pharmaceutics18020264 (Table 8, CC BY 4.0). Test vs Reference.",
            "specs": [
                ("Assay", 90.0, 110.0, "%"),
                ("Impurities", 0.0, 2.0, "%"),
            ],
        },
        {
            "product_id": "LIT-FEX",
            "product_name": "Fexofenadine HCl (PMC12196470)",
            "strength": "Miniaturized",
            "dosage_form": "Tablet",
            "packaging_type": "Closed Container",
            "shelf_life_months": 24,
            "long_term_condition": "25°C / 60% RH",
            "accelerated_condition": "40°C / 75% RH",
            "description": "REAL published stability data: Song WY et al. (2025), Pharmaceutics, PMC12196470, DOI:10.3390/pharmaceutics17060756 (Table 6, CC BY 4.0). Assay 93-107%, Diss >=80%, Imp <=0.5%.",
            "specs": [
                ("Assay", 93.0, 107.0, "%"),
                ("Dissolution", 80.0, 100.0, "%"),
                ("Impurities", 0.0, 0.5, "%"),
            ],
        },
    ]

    rows: list[dict] = []
    base_date = date(2024, 1, 1)

    for m, a_mg, p_mg, imp in zip(months_24, asa_mg, pcm_mg, tot_imp_eff):
        rows.append(
            {
                "product_id": "LIT-ASA-300",
                "batch_id": "PMC13185929-ASA",
                "storage_condition": "25°C / 60% RH",
                "time_point_month": float(m),
                "assay": round(a_mg / 300.0 * 100.0, 2),
                "dissolution": None,
                "hardness": None,
                "friability": None,
                "disintegration": dt_eff.get(m),
                "impurities": imp,
                "tested_date": _add_months(base_date, m),
                "notes": f"PMC13185929 Table 11 ({a_mg} mg / 300 mg; total impurities {imp}%)",
            }
        )
        rows.append(
            {
                "product_id": "LIT-PCM-200",
                "batch_id": "PMC13185929-PCM",
                "storage_condition": "25°C / 60% RH",
                "time_point_month": float(m),
                "assay": round(p_mg / 200.0 * 100.0, 2),
                "dissolution": None,
                "hardness": None,
                "friability": None,
                "disintegration": dt_eff.get(m),
                "impurities": imp,
                "tested_date": _add_months(base_date, m),
                "notes": f"PMC13185929 Table 11 ({p_mg} mg / 200 mg; total impurities {imp}%)",
            }
        )

    # Exact Table 8 (PMC12944620): Amiodarone HCl Test & Reference
    ami_data = [
        ("PMC12944620-TEST", "25°C / 60% RH", 0, 96.2, 0.17),
        ("PMC12944620-TEST", "25°C / 60% RH", 1, 93.7, 0.15),
        ("PMC12944620-TEST", "25°C / 60% RH", 3, 94.6, 0.23),
        ("PMC12944620-TEST", "25°C / 60% RH", 6, 97.3, 0.31),
        ("PMC12944620-TEST", "40°C / 75% RH", 0, 96.2, 0.17),
        ("PMC12944620-TEST", "40°C / 75% RH", 1, 94.5, 0.34),
        ("PMC12944620-TEST", "40°C / 75% RH", 3, 96.6, 0.70),
        ("PMC12944620-TEST", "40°C / 75% RH", 6, 97.1, 0.81),
        ("PMC12944620-REF", "25°C / 60% RH", 0, 97.8, 0.37),
        ("PMC12944620-REF", "25°C / 60% RH", 1, 95.9, 0.35),
        ("PMC12944620-REF", "25°C / 60% RH", 3, 97.8, 0.40),
        ("PMC12944620-REF", "25°C / 60% RH", 6, 97.4, 0.42),
        ("PMC12944620-REF", "40°C / 75% RH", 0, 97.8, 0.37),
        ("PMC12944620-REF", "40°C / 75% RH", 1, 94.2, 0.61),
        ("PMC12944620-REF", "40°C / 75% RH", 3, 97.2, 1.08),
        ("PMC12944620-REF", "40°C / 75% RH", 6, 98.9, 1.09),
    ]
    for bid, cond, m, assay, imp in ami_data:
        rows.append(
            {
                "product_id": "LIT-AMI",
                "batch_id": bid,
                "storage_condition": cond,
                "time_point_month": float(m),
                "assay": assay,
                "dissolution": None,
                "hardness": None,
                "friability": None,
                "disintegration": None,
                "impurities": imp,
                "tested_date": _add_months(date(2025, 1, 1), m),
                "notes": f"PMC12944620 Table 8 (total impurities {imp}%)",
            }
        )

    # Exact Table 6 (PMC12196470): Fexofenadine HCl miniaturized tablet (40°C / 75% RH)
    # Dissolution reported as ranges: 96-98%, 96-99%, 96-99% -> midpoints 97.0, 97.5, 97.5%
    fex_data = [
        (0, 99.1, 97.0, 0.1, "range 96-98%"),
        (3, 99.0, 97.5, 0.1, "range 96-99%"),
        (6, 99.2, 97.5, 0.1, "range 96-99%"),
    ]
    for m, assay, diss, imp, dnote in fex_data:
        rows.append(
            {
                "product_id": "LIT-FEX",
                "batch_id": "PMC12196470-FEX",
                "storage_condition": "40°C / 75% RH",
                "time_point_month": float(m),
                "assay": assay,
                "dissolution": diss,
                "hardness": None,
                "friability": None,
                "disintegration": None,
                "impurities": imp,
                "tested_date": _add_months(date(2024, 6, 1), m),
                "notes": f"PMC12196470 Table 6 (dissolution {dnote}; total impurities {imp}%)",
            }
        )

    return products, rows


def ensure_literature_data(db) -> int:
    """Idempotently load verified open-access PMC stability datasets if not present.

    Safe to call on Streamlit Community Cloud startup when stability.db is fresh.
    Returns the number of inserted rows.
    """
    products, rows = build_literature_rows()
    for p in products:
        if not db.get(Product, p["product_id"]):
            db.add(
                Product(
                    product_id=p["product_id"],
                    product_name=p["product_name"],
                    strength=p["strength"],
                    dosage_form=p["dosage_form"],
                    packaging_type=p["packaging_type"],
                    shelf_life_months=p["shelf_life_months"],
                    long_term_condition=p["long_term_condition"],
                    accelerated_condition=p["accelerated_condition"],
                    description=p["description"],
                )
            )
            db.flush()
            for tname, lo, hi, unit in p["specs"]:
                db.add(
                    Specification(
                        product_id=p["product_id"],
                        test_name=tname,
                        lower_limit=lo,
                        upper_limit=hi,
                        unit=unit,
                    )
                )
    db.commit()

    inserted = 0
    for r in rows:
        if not db.get(Batch, r["batch_id"]):
            mfg = date(2024, 1, 1)
            db.add(
                Batch(
                    batch_id=r["batch_id"],
                    product_id=r["product_id"],
                    manufacturing_date=mfg,
                    expiry_date=_add_months(mfg, 24),
                    batch_size="Published Study Batch",
                    packaging_type=next(
                        p["packaging_type"] for p in products if p["product_id"] == r["product_id"]
                    ),
                    notes=r["notes"].split(" (")[0],
                )
            )
            db.flush()
        existing_res = (
            db.query(StabilityResult)
            .filter_by(
                batch_id=r["batch_id"],
                storage_condition=r["storage_condition"],
                time_point_month=r["time_point_month"],
            )
            .first()
        )
        if not existing_res:
            db.add(StabilityResult(**{k: v for k, v in r.items() if k != "product_id"}))
            inserted += 1
    db.commit()
    return inserted


def main() -> None:
    init_db()
    products, rows = build_literature_rows()

    # 1. Export clean cited CSV for reproducibility and Excel inspection
    df_csv = pd.DataFrame(rows)
    df_csv.to_csv(CSV_OUT, index=False)
    print(f"[OK] Saved {len(df_csv)} verified real literature rows to {CSV_OUT}")

    # 2. Upsert products, specs, batches, and results into SQLite DB
    with SessionLocal() as db:
        for p in products:
            existing_p = db.get(Product, p["product_id"])
            if not existing_p:
                db.add(
                    Product(
                        product_id=p["product_id"],
                        product_name=p["product_name"],
                        strength=p["strength"],
                        dosage_form=p["dosage_form"],
                        packaging_type=p["packaging_type"],
                        shelf_life_months=p["shelf_life_months"],
                        long_term_condition=p["long_term_condition"],
                        accelerated_condition=p["accelerated_condition"],
                        description=p["description"],
                    )
                )
                db.flush()
                for tname, lo, hi, unit in p["specs"]:
                    db.add(
                        Specification(
                            product_id=p["product_id"],
                            test_name=tname,
                            lower_limit=lo,
                            upper_limit=hi,
                            unit=unit,
                        )
                    )
        db.commit()

        inserted = 0
        updated = 0
        for r in rows:
            if not db.get(Batch, r["batch_id"]):
                mfg = date(2024, 1, 1)
                db.add(
                    Batch(
                        batch_id=r["batch_id"],
                        product_id=r["product_id"],
                        manufacturing_date=mfg,
                        expiry_date=_add_months(mfg, 24),
                        batch_size="Published Study Batch",
                        packaging_type=next(
                            p["packaging_type"] for p in products if p["product_id"] == r["product_id"]
                        ),
                        notes=r["notes"].split(" (")[0],
                    )
                )
                db.flush()
            existing_res = (
                db.query(StabilityResult)
                .filter_by(
                    batch_id=r["batch_id"],
                    storage_condition=r["storage_condition"],
                    time_point_month=r["time_point_month"],
                )
                .first()
            )
            if existing_res:
                for col in ("assay", "dissolution", "hardness", "friability", "disintegration", "impurities", "tested_date", "notes"):
                    setattr(existing_res, col, r[col])
                updated += 1
            else:
                db.add(StabilityResult(**{k: v for k, v in r.items() if k != "product_id"}))
                inserted += 1
        db.commit()
        print(f"[OK] SQLite literature import: inserted={inserted}, updated={updated}")
        print(f"[OK] Database Overview: {get_system_overview(db)}")

        # 3. REAL TEMPORAL BACKTEST: Train ONLY on 0–12m real data, predict 18m & 24m!
        print("\n=== REAL PUBLISHED DATA TEMPORAL BACKTEST (PMC13185929, 25°C / 60% RH) ===")
        print("Training on ONLY Months 0, 3, 6, 9, 12 -> Predicting held-out Months 18 & 24")
        for pid, bid in [("LIT-ASA-300", "PMC13185929-ASA"), ("LIT-PCM-200", "PMC13185929-PCM")]:
            actuals = {
                int(r["time_point_month"]): r["assay"]
                for r in rows
                if r["product_id"] == pid and r["time_point_month"] in (18, 24)
            }
            train_pts = [
                {"time_point_month": r["time_point_month"], "assay": r["assay"]}
                for r in rows
                if r["product_id"] == pid and r["time_point_month"] <= 12
            ]
            res = predict_stability(
                db=db,
                product_id=pid,
                storage_condition="25°C / 60% RH",
                manual_points=train_pts,
                horizon_months=[18, 24, 30, 36],
                model_type="linear",
            )
            fc = res["forecasts"]["Assay"]
            preds = {h["month"]: h for h in fc["horizon_predictions"]}
            y_true = [actuals[18], actuals[24]]
            y_pred = [preds[18]["predicted"], preds[24]["predicted"]]
            mae_holdout = mean_absolute_error(y_true, y_pred)
            print(f"\n[{pid} | {bid}] Slope={fc['slope_per_month']:+.4f} %/mo | Holdout MAE (M18 & M24)={mae_holdout:.2f}%")
            for m in (18, 24):
                p = preds[m]
                in_ci = p["lower_95"] <= actuals[m] <= p["upper_95"]
                print(
                    f"  Month {m}: Actual={actuals[m]:.2f}% | Predicted={p['predicted']:.2f}% "
                    f"| Err={p['predicted']-actuals[m]:+.2f}% | 95% CI [{p['lower_95']:.2f}, {p['upper_95']:.2f}] (covered={in_ci})"
                )
            p30 = preds[30]
            p36 = preds[36]
            print(f"  Future Forecast -> M30: {p30['predicted']:.2f}% ({p30['status']}) | M36: {p36['predicted']:.2f}% ({p36['status']})")
            print(f"  Est Shelf Life (95% LCB): {res['estimated_shelf_life_95_months']} mo | Risk: {res['risk_level']} ({res['risk_score']}/100)")

        # 4. Also fit & report full-data model stats for all 4 real literature products
        print("\n=== FULL REAL LITERATURE MODEL SUMMARY ===")
        for pid, cond, bid in [
            ("LIT-ASA-300", "25°C / 60% RH", "PMC13185929-ASA"),
            ("LIT-PCM-200", "25°C / 60% RH", "PMC13185929-PCM"),
            ("LIT-AMI", "25°C / 60% RH", "PMC12944620-TEST"),
            ("LIT-AMI", "40°C / 75% RH", "PMC12944620-TEST"),
            ("LIT-FEX", "40°C / 75% RH", "PMC12196470-FEX"),
        ]:
            res = predict_stability(db, pid, cond, batch_id=bid, horizon_months=[18, 24, 30, 36], model_type="auto")
            fc = res["forecasts"]["Assay"]
            a24 = next(h["predicted"] for h in fc["horizon_predictions"] if h["month"] == 24)
            print(
                f"  {pid:12s} | {bid:16s} | {cond:13s} | Model={fc['model_used']:18s} "
                f"| R2={fc['r2']:+.3f} | MAE={fc['mae']:.2f}% | Slope={fc['slope_per_month']:+.4f}/mo "
                f"| @24m={a24:.2f}% | Risk={res['risk_level']} ({res['risk_score']})"
            )

        # 5. Impurity degradation kinetics (real PMC12944620 & PMC13185929)
        print("\n=== REAL TOTAL IMPURITY RISE RATES (FROM PUBLISHED TABLES) ===")
        for label, sub in [
            ("PMC13185929 Eff. Tablet (25°C/60% RH, 0-24m)", [r for r in rows if r["product_id"] == "LIT-ASA-300"]),
            ("PMC12944620 AM-Test (25°C/60% RH, 0-6m)", [r for r in rows if r["batch_id"] == "PMC12944620-TEST" and "25" in r["storage_condition"]]),
            ("PMC12944620 AM-Test (40°C/75% RH, 0-6m)", [r for r in rows if r["batch_id"] == "PMC12944620-TEST" and "40" in r["storage_condition"]]),
            ("PMC12944620 AM-Ref  (25°C/60% RH, 0-6m)", [r for r in rows if r["batch_id"] == "PMC12944620-REF" and "25" in r["storage_condition"]]),
            ("PMC12944620 AM-Ref  (40°C/75% RH, 0-6m)", [r for r in rows if r["batch_id"] == "PMC12944620-REF" and "40" in r["storage_condition"]]),
        ]:
            xs = np.array([r["time_point_month"] for r in sub], dtype=float)
            ys = np.array([r["impurities"] for r in sub], dtype=float)
            slope, intercept = np.polyfit(xs, ys, 1)
            r2 = float(np.corrcoef(xs, ys)[0, 1] ** 2) if np.std(ys) > 1e-8 else 1.0
            print(f"  {label:46s}: {ys[0]:.2f}% -> {ys[-1]:.2f}% | slope={slope:+.4f}%/mo | R2={r2:.3f} | proj@24m={intercept+slope*24:.2f}%")


if __name__ == "__main__":
    main()
