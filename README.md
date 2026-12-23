# PharmaStability AI — Medicine Strength & Shelf-Life Predictor

A B.Pharm mini / final-year project for **pharmaceutical tablet stability monitoring, product-specific specification validation, Out-of-Trend (OOT) detection, and per-product AI shelf-life prediction** with plain-English root-cause explanations (*How it happened, Why it happened, and How to prevent it*).

> **Disclaimer:** Designed for educational and student research demonstration — not a validated commercial GMP release system.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit + Plotly Dashboard (app.py)"] --> SVC["Shared Service Layer (backend/)"]
    API["FastAPI REST API (backend/main.py)"] --> SVC
    SVC --> VAL["Spec Validation & OOT Engine (validation.py)"]
    SVC --> ML["Per-Product ML & Explainer (ml_engine.py)"]
    SVC --> UP["CSV/Excel Upload Pipeline (upload_service.py)"]
    SVC --> DB[("SQLite / PostgreSQL (SQLAlchemy ORM)")]
```

## Database Schema (4 Normalized Tables)

1. **`products` (Product Master):** `product_id`, `product_name`, `strength`, `dosage_form` (defaults to `Tablet`, extensible to syrups/suspensions/injections), `packaging_type`, `shelf_life_months`, `long_term_condition`, `accelerated_condition`.
2. **`specifications` (Specification Master):** `spec_id`, `product_id` (FK), `test_name`, `lower_limit`, `upper_limit`, `unit` — guarantees **no universal limits**; every product loads its own limits dynamically.
3. **`batches` (Batch Master):** `batch_id`, `product_id` (FK), `manufacturing_date`, `expiry_date`, `batch_size`, `packaging_type`, `notes`.
4. **`stability_results` (Stability Results):** `result_id`, `batch_id` (FK), `storage_condition`, `time_point_month`, `assay`, `dissolution`, `hardness`, `friability`, `disintegration`, `impurities` (reserved for Phase 3), `tested_date`, `notes`.

## Seeded Demo Dataset (Auto-Created on First Run)

| Product ID | Product | Key Specs | Batches | Highlight |
|---|---|---|---|---|
| `PCM-500` | Paracetamol 500 mg Tablet | Assay 95–105%, Diss ≥80%, Hard 5–8, Fria ≤1% | 4 historical (0–24m) + `PCM-2501` (0–12m) | `PCM-2404` has an OOT moisture dip |
| `MET-500` | Metformin 500 mg Tablet | Assay **98–102%**, Diss **≥85%**, Hard 8–12, Fria ≤0.8% | 4 historical (0–24m) + `MET-2501` (0–12m) | `MET-2403` hits OOS at 24m; narrow assay risk |
| `ATR-10` | Atorvastatin 10 mg Tablet | Assay 95–105%, Diss ≥80%, Hard 4–7, Fria ≤1% | 3 historical (0–24m) + `ATR-2501` (0–6m) | Early 6-month prediction & High-risk alert |

## How the AI Predictor Works

- **Strict Product Isolation:** Trains **only** on historical batches of the selected `product_id` and `storage_condition` (never pools Paracetamol with Metformin).
- **Batch-Calibrated Kinetics:** Combines historical degradation behavior from past batches of that product with the target batch's own early data (e.g., 0, 3, 6, 12 months) to forecast 18, 24, 30, 36+ months.
- **Model Selection (`auto`):** Evaluates Linear Kinetics (ICH Q1E-style zero-order) vs Ridge Polynomial (Degree 2) via cross-validation (`MAE` & `R²`), plus optional Random Forest with linear extrapolation tail.
- **Uncertainty & Shelf-Life:** Computes **95% Student-t prediction intervals** and reports both mean-trend crossing month and conservative 95% lower-bound crossing month.
- **Risk Score (0–100):** Mapped transparently to `Low`, `Medium`, or `High`.
- **Explainability Engine:** Generates **How It Happened**, **Why It Happened**, and **How to Prevent It (CAPA)** recommendations tailored to Assay, Dissolution, Hardness, Friability, Disintegration, and 40°C vs 30°C acceleration factor.

## Quick Start

### 1. Run the Streamlit Dashboard (Recommended)
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run the FastAPI REST API (Optional, Swagger Docs at `/docs`)
```bash
uvicorn backend.main:app --reload
```

### 3. Free Online Hosting Options

#### Option A: Streamlit Community Cloud (Full Python App — Recommended)
1. Go to [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → choose repository **`saaqibA21/pharmedstrength`**, branch **`main`**, main file path **`app.py`**.
3. Click **Deploy**. On first startup, the app automatically initializes SQLite, seeds the 3 demo products, and imports the 4 real open-access Europe PMC tablet stability datasets (`LIT-ASA-300`, `LIT-PCM-200`, `LIT-AMI`, `LIT-FEX`).

#### Option B: GitHub Pages (Static Client-Side Edition in `docs/`)
1. Open repository **Settings → Pages**.
2. Under **Build and deployment**, select **Source: Deploy from a branch**, **Branch: `main`**, folder **`/docs`**, and click **Save**.
3. Your static interactive edition (runs 100% in the browser with Plotly.js + `localStorage`) will be live at `https://saaqiba21.github.io/pharmedstrength/`.
4. Whenever you update `stability.db`, run `python export_static_data.py` to refresh `docs/data.json`.

### 4. Try Sample Upload Files
Sample files are included in `sample_data/`:
- `sample_data/paracetamol_new_batch.csv` — upload under `PCM-500`
- `sample_data/metformin_new_batch.xlsx` — upload under `MET-500` (includes an intentional borderline/OOS row to demonstrate automatic validation)
