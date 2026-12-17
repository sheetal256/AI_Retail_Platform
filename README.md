# AI-Powered Retail Store Intelligence and Transformation Platform

A locally runnable capstone decision-support web application built from the supplied **Capstone Project Proposal** (`Capstone Project Proposal (2) (1).pdf`) and historical inventory dataset (`retail_store_inventory.csv`).

It provides retail store managers with historical sales and inventory analytics, leakage-free demand forecasting, stockout/excess-stock risk detection, conservative reorder and inter-store stock transfer recommendations, what-if scenario simulation, daily/weekly/monthly reports with natural-language executive briefings, draft purchase orders for human approval, user-supplied secondary supplier quote comparison, threshold-based alerts, a grounded retail assistant, and a product website Plans & Integrations overview.

---

## Architecture & Technology Choices

- **Backend (`FastAPI` + `Uvicorn`):** Selected over Flask for built-in Pydantic schema validation, automatic OpenAPI docs (`/docs`), and clean structured JSON/CSV/HTML responses.
- **Database (`SQLite`):** Used instead of MySQL as the zero-config local default so the prototype runs out of the box on any student laptop without installing or running a separate MySQL daemon (`artifacts/retail_platform.db`). Stores alert thresholds, alert acknowledge/dismiss states, and Purchase Order drafts.
- **Analytics & Machine Learning (`Pandas`, `NumPy`, `scikit-learn`, `XGBoost`):**
  - **Baseline:** 30-day rolling moving average (`Baseline MA-30`, past-only)
  - **Machine Learning:** `RandomForestRegressor` (past-only), `XGBRegressor` (past-only strict horizon), `XGBRegressor` (opening-stock-aware same-day capacity), and `XGBClassifier` (low ending-stock risk)
  - **Neural Network:** `MLPRegressor` (`scikit-learn` neural network, past-only)
  - **Optional Deep Learning (LSTM/GRU):** TensorFlow/Keras is not installed in the default environment (`ENABLE_LSTM=false`), so no LSTM model is claimed active unless TensorFlow is installed and enabled.
- **Frontend (`Bootstrap 5` + `Plotly.js`):** Responsive tabbed dashboard with global date, store, product, category, and region filters, plus clear visual tags separating **Observed CSV**, **Model Estimate**, and **Rule / Simulation**.
- **Retail Assistant:** Runs out of the box in **Local Grounded Analytics Mode** (deterministic context retrieval over the filtered dataset and model metrics—no API key required). Optionally connects to an OpenAI-compatible LLM server-side when `OPENAI_API_KEY` is configured in `.env`.

---

## Project Structure

```text
├── app/
│   ├── __init__.py
│   ├── auth.py            # PBKDF2 password hashing & SQLite session cookies
│   ├── config.py          # Env settings, CSV path resolution, assumption defaults
│   ├── database.py        # SQLite persistence (users, sessions, alerts, POs, quotes)
│   ├── data_loader.py     # Strict 15-column CSV validation, audit, & filtering
│   ├── forecasting.py     # Chronological split, leakage-free models, horizon forecast
│   ├── analytics.py       # KPIs, drivers, risk classification, transfers, what-if, alerts
│   ├── reports.py         # Daily/weekly/monthly CSV/HTML + NL narrative + PO exports
│   ├── suppliers.py       # Secondary user-supplied supplier CSV & quote scorecard
│   ├── assistant.py       # Grounded local RAG assistant + optional LLM client
│   └── main.py            # FastAPI routes, CLI entrypoint, CSV upload validation
├── data/
│   └── retail_store_inventory.csv  # Portable copy of the supplied dataset
├── static/
│   ├── css/styles.css
│   └── js/dashboard.js
├── templates/
│   ├── index.html
│   └── login.html
├── tests/
│   ├── test_data_loader.py
│   ├── test_forecasting.py
│   ├── test_analytics.py
│   ├── test_api.py
│   ├── test_auth_and_roadmap.py
│   └── test_suppliers_and_reports.py
├── artifacts/             # Auto-created at runtime (SQLite DB + joblib model cache)
├── .env.example
├── requirements.txt
└── README.md
```

---

## Prerequisites

- **Python 3.11 – 3.13** (verified on Windows Python `3.13.14`)
- Primary dataset at `C:\Users\gaura\Downloads\retail_store_inventory.csv` **or** the bundled portable copy at `data/retail_store_inventory.csv`

---

## Setup & Run Instructions (Windows PowerShell)

1. **Open PowerShell in the project folder:**
   ```powershell
   cd "c:\Users\gaura\Downloads\ai rental store"
   ```

2. **Create and activate a virtual environment (if not already created):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install pinned dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. *(Optional)* **Copy `.env.example` to `.env` to customize settings or add an optional LLM key:**
   ```powershell
   Copy-Item .env.example .env
   ```

5. **Start the application:**
   ```powershell
   .\.venv\Scripts\python.exe -m app.main
   ```
   To specify a custom CSV path explicitly:
   ```powershell
   .\.venv\Scripts\python.exe -m app.main --data-path "C:\Users\gaura\Downloads\retail_store_inventory.csv"
   ```

6. **Open in your browser & Sign In:**
   - **Login / Dashboard URL:** `http://127.0.0.1:8000` (redirects to `/login` when signed out; auto-selects `8001`–`8025` if port `8000` is occupied)
   - **Pre-Seeded Local Demo Credentials:** `manager@retailai.local` / `RetailDemo#2026` (or register a new account directly on the Login page)
   - **API Health / Audit Check:** `http://127.0.0.1:8000/api/health`
   - **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

*(First startup fits the models on 73,100 rows in ~15–25 seconds and caches them to `artifacts/model_cache.joblib`; subsequent starts load in under a second.)*

### Cross-Platform (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.main --data-path data/retail_store_inventory.csv
```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Observed Dataset Audit, Methodology & Limitations

### 1. Observed CSV Facts (`retail_store_inventory.csv`)
- **Rows & Columns:** `73,100` rows × `15` required columns, `0` missing cells, `0` exact duplicate rows.
- **Date Range:** `2022-01-01` to `2024-01-01` (`731` unique dates).
- **Dimensions:** `5` stores (`S001`–`S005`), `20` products (`P0001`–`P0020`), `5` categories (`Clothing`, `Electronics`, `Furniture`, `Groceries`, `Toys`), `4` regions (`East`, `North`, `South`, `West`).
- **Structural Note:** In this synthetic CSV, `Category` and `Region` vary across dates for the same `(Store ID, Product ID)`. Inventory snapshots display the latest observed `Category`/`Region` on the snapshot date alongside historical averages.

### 2. Forecasting Target & Target-Leakage Prevention
- **Target:** Historical `Units Sold`. On `369` rows (`0.505%`), `Units Sold == Inventory Level`, meaning observed sales were stock-capped and may understate unconstrained demand.
- **Leakage Guard:** The CSV's `Demand Forecast` column tracks `Units Sold` closely (overall MAE ~8.34, including negative values when `Units Sold` is near zero). It is **strictly excluded** from all ML/DL training and inference features and is shown only as an optional visual reference line.

### 3. Chronological Split & Observed Metrics
No random splits are used. After 30-day lag warm-up (`2022-01-08` onward):
- **Train:** `2022-01-08` to `2023-07-04` (`54,300` rows)
- **Validation:** `2023-07-05` to `2023-10-02` (`9,000` rows)
- **Test:** `2023-10-03` to `2024-01-01` (`9,100` rows)

Observed evaluation metrics on `retail_store_inventory.csv`:

| Model | Feature Scope | Val MAE | Val RMSE | Test MAE | Test RMSE |
|---|---|---:|---:|---:|---:|
| Baseline (30-Day Moving Avg) | Past-only (strict horizon) | 90.47 | 110.80 | 89.65 | 109.98 |
| Random Forest Regressor | Past-only (strict horizon) | 89.41 | 109.04 | 88.56 | 108.21 |
| XGBoost Regressor (Horizon) | Past-only (strict horizon) | 89.67 | 109.29 | 88.69 | 108.48 |
| Neural Network (MLP) | Past-only (strict horizon) | 89.85 | 109.66 | 89.02 | 108.74 |
| XGBoost (Opening-Stock-Aware) | Uses start-of-day `Inventory Level` | 68.25 | 87.63 | 69.16 | 88.31 |

*Why opening-stock-aware error is lower:* In this dataset, `Units Sold` is bounded by `Inventory Level` (correlation `0.59`), whereas lagged `Units Sold` autocorrelation is near zero (`~0.00`). For multi-day future horizons where future daily stock is simulated, strict past-only models are used by default and uncertainty bands (`±1.28 × Test RMSE`) are displayed alongside explicit weather/promo baseline assumptions.

**Low Ending-Stock Risk Classifier (`XGBClassifier`):**
- **Label Definition:** `Ending Inventory < 30 units` (`Inventory Level - Units Sold < 30`).
- **Class Balance:** `15.03%` Train, `14.96%` Val, `15.46%` Test.
- **Observed Test Metrics:** Precision `0.281`, Recall `0.584`, F1 `0.379` (used as an early-warning triage signal paired with days-of-cover rules).

### 4. Unavailable Secondary Data & Operational Assumptions
The supplied CSV does **not** contain product/store human names, supplier details, unit costs/profit margins, lead times, minimum order quantities (MOQ), shelf life, or geographic coordinates. Therefore:
- **Gross Revenue** is an estimate (`Units Sold × Price × (1 - Discount/100)`), not net profit.
- **Reorder Quantities** use configurable defaults (`lead_time_days = 3.0`, `safety_days = 1.5`, `target_cover_days = 7.0`) and remain editable.
- **Purchase Order Drafts** stay in `DRAFT (Pending Manager Approval)` status locally in SQLite, visibly mark Supplier and Unit Cost as `Not provided in dataset`, and never connect to external suppliers or POS systems.

---

## Troubleshooting

- **Windows Application Control / DLL load failed (`pandas` or `scikit-learn`):** Keep the exact pinned versions in `requirements.txt` (`pandas==2.2.3`, `numpy==2.4.6`, `scipy==1.15.2`, `scikit-learn==1.6.1`, `xgboost==3.4.1`), which were verified to load cleanly under Windows Application Control.
- **Dataset not found at startup:** Verify `C:\Users\gaura\Downloads\retail_store_inventory.csv` exists, or pass `--data-path data/retail_store_inventory.csv`, or set `DATA_CSV_PATH` in `.env`.
- **Port 8000 already in use:** Run `.\.venv\Scripts\python.exe -m app.main --port 8080`.
