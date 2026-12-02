# AI-Powered Retail Demand Forecasting & Inventory Risk Prediction

Using historical sales and customer review sentiment (BERT + Time Series + XGBoost) to forecast weekly product demand and classify inventory into **Healthy**, **Understock Risk**, **Overstock Risk**, or **Obsolescence Risk**.

> **Note:** Risk classification results are a **proof of concept on simulated inventory** (Olist has no real stock-on-hand data). Demand forecasting and sentiment signals are validated on real sales and review data.

## Project Structure

```text
├── config.yaml                 # Dual-mode configuration (general / fmcg)
├── requirements.txt            # Python dependencies
├── README.md
├── docs/
│   └── problem_statement.md    # Problem statement, fixed label rules & metrics
├── data/
│   ├── raw/
│   │   ├── olist/              # Raw Olist Brazilian E-Commerce CSVs
│   │   └── fmcg/               # Raw FMCG datasets (Mode B, later phase)
│   └── processed/              # Cleaned Parquet tables
├── notebooks/                  # Exploratory data understanding notebooks
├── src/
│   ├── pipeline.py             # Entry point (reads config, dispatches mode)
│   ├── utils.py                # Config loading & shared helpers
│   ├── data_prep.py            # Shared data preparation helpers
│   ├── sentiment.py            # BERT sentiment pipeline (Phase 3)
│   ├── features.py             # Shared base feature engineering (Phase 4)
│   ├── forecast.py             # XGBoost demand forecaster (Phase 5)
│   ├── risk_model.py           # Stock simulation & risk classifier (Phase 6)
│   └── modes/
│       ├── general.py          # Mode A: Olist general retail logic
│       └── fmcg.py             # Mode B: FMCG logic (later phase)
├── models/                     # Saved trained models
├── app/
│   └── app.py                  # Streamlit dashboard (Phase 8)
└── tests/                      # Pytest unit & leakage tests
```

## Setup (Phase 0)

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Dataset Acquisition (Phase 1 — Olist)

Download the **Olist Brazilian E-Commerce Public Dataset** from Kaggle:
- URL: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Extract all CSV files into `data/raw/olist/`.

Expected files in `data/raw/olist/`:
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `product_category_name_translation.csv` (recommended)
- Optional tables (`olist_customers_dataset.csv`, `olist_sellers_dataset.csv`, `olist_order_payments_dataset.csv`, `olist_geolocation_dataset.csv`)

Run the Phase 1 data understanding check:
```powershell
.venv\Scripts\python.exe -m src.modes.general --inspect
```
