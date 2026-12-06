# AI-Powered Retail Demand Forecasting & Inventory Risk Prediction

Using historical sales and customer review sentiment (BERT + Time Series + XGBoost) to forecast weekly product demand (`+1` to `+4` weeks) and classify inventory into **Healthy**, **Understock Risk**, **Overstock Risk**, or **Obsolescence Risk**.

> **Important Note:** Demand forecasting and BERT sentiment signals are validated on real Olist sales and reviews. **Risk classification results are a proof of concept on simulated inventory** (Olist has no real stock-on-hand data).

---

## Architecture & Workflow (Two Layers)

1. **Global Layer (Offline, Frozen After Training):**
   - Cleans Olist sales into Monday–Sunday weekly series (`src/data_prep.py`), scores Portuguese reviews with multilingual BERT (`src/sentiment.py`), engineers leakage-free `<= t` features (`src/features.py`), trains per-horizon XGBoost forecasters (`+1w` to `+4w`, `src/forecast.py`), and trains a 5-seed simulated-inventory XGBoost risk classifier (`src/risk_model.py`).
2. **Retailer Layer (Per-Workspace Continuous Learning):**
   - Each retailer gets an isolated workspace under `data/workspaces/<retailer_id>/` (`src/storage.py`) with merged weekly Parquet tables and an append-only SQLite `prediction_log`.
   - Uploaded CSVs are validated in memory (`src/validate.py`) and routed per product (`src/predict.py`) to global XGBoost (with/without sentiment) or 4-week moving average (**Low confidence** for short history, out-of-scale, or `>50%` zero weeks).
   - When actuals arrive (`src/actuals.py`), completed target weeks are matched to `prediction_log` to compute group-sum WAPE, Accuracy, MAE, RMSE, Bias, Hit rate, segment breakdowns, and drift/bias alerts.
   - Once unlocked (`>= 26` weeks, `>= 10` products, `>= 500` rows/horizon), `src/retailer_model.py` trains/updates **River `ARFRegressor`** correction models on clipped log-ratio residuals and promotes updates only if they pass the champion-vs-challenger gate (`>= 3%` relative WAPE gain, `<= 2%` worst-horizon regression).

## Project Structure

```text
├── config.yaml                 # Configuration, thresholds & upload column synonyms
├── requirements.txt            # Pinned Python dependencies
├── run_pipeline.py             # Single-command offline pipeline & dashboard precomputation
├── README.md
├── docs/
│   ├── problem_statement.md    # Problem statement, fixed label rules & metrics
│   ├── sentiment_validation.md # Phase 3 BERT vs. star-rating validation
│   ├── baseline_scores.md      # Phase 4 baseline error scores
│   ├── forecast_results.md     # Phase 5 XGBoost vs. baselines & ablation
│   ├── risk_results.md         # Phase 6 5-seed risk classification summary
│   ├── evaluation_report.md    # Phase 7 slice breakdowns & example explanations
│   ├── final_report.md         # Consolidated Phase 9 final report
│   ├── demo_script.md          # 5-minute demo walkthrough
│   └── eda/                    # Generated EDA, error, importance & confusion plots
├── data/
│   ├── raw/olist/              # Raw Olist Brazilian E-Commerce CSVs
│   └── processed/general/      # Cleaned Parquet tables & precomputed dashboard files
├── notebooks/                  # Data understanding & evaluation notebooks
├── src/
│   ├── pipeline.py             # Mode dispatcher
│   ├── modes/general.py        # Mode A: Olist loading & future-based risk label rules
│   ├── modes/fmcg.py           # Mode B placeholder (not yet implemented)
│   ├── data_prep.py            # Weekly sales aggregation, zero-filling & spike flags
│   ├── sentiment.py            # Multilingual BERT review scoring & weekly smoothing
│   ├── features.py             # Leakage-free lag, rolling, trend, calendar & sentiment features
│   ├── forecast.py             # Time-series baselines & per-horizon XGBoost forecasters
│   ├── risk_model.py           # Stock simulation & 5-seed XGBoost risk classifier
│   ├── evaluate.py             # Feature importance, slice breakdowns & explanations
│   ├── validate.py             # Phase 8b CSV upload validation & column mapping
│   └── predict.py              # Phase 8b unified scoring router for uploaded CSVs
├── models/general/             # Saved XGBoost models & feature/scale metadata
├── app/
│   ├── app.py                  # Streamlit dashboard (Overview, Detail, Reviews, What-If, Upload)
│   └── templates/              # Downloadable CSV templates for Phase 8b upload
└── tests/                      # Pytest unit, leakage, parity & end-to-end tests
```

---

## Setup & Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the **Olist Brazilian E-Commerce Public Dataset** from Kaggle (`https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce`) and extract all CSV files into `data/raw/olist/`.

---

## How to Run

### 1. Run Full Offline Pipeline (Re-train Models & Precompute Dashboard)
```powershell
.venv\Scripts\python.exe run_pipeline.py --all
```
To re-train on your own dataset offline, point `general.raw_dir` in `config.yaml` to your CSVs (in Olist format) or adapt `src/modes/general.py`, then run `run_pipeline.py --all`. (In-app CSV upload scores using the saved models without retraining.)

### 2. Launch the Streamlit Dashboard
```powershell
.venv\Scripts\python.exe -m streamlit run app/app.py
```

### 3. Run Automated Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Results Summary (Olist Mode A — 93 Selected Products)

- **BERT Sentiment Validation (`nlptown/bert-base-multilingual-uncased-sentiment` on 4,808 reviews):**
  - Pearson correlation with 1–5 star ratings: `0.7499` | Spearman: `0.6955`.
- **Demand Forecasting (Test Split, 8-week gap):**
  - XGBoost beats Naive, Holt-Winters, and Seasonal Naive at horizons `+1w`–`+3w` and achieves the lowest RMSE at `+1w` (`1.648`) and `+2w` (`1.656`).
  - `moving_avg_4w` remains stronger on WAPE (`83.8%`–`90.6%` vs. `88.7%`–`125.4%`) due to low-volume intermittent test demand (`~1.2` units/week).
  - **Sentiment Ablation:** Adding sentiment slightly improves `+1w` WAPE (`-0.41 pp`, `89.08%` → `88.66%`) and is neutral-to-slightly negative at `+2w`–`+4w`.
- **Inventory Risk Classification *(Proof of Concept on Simulated Inventory, 5 Seeds)*:**
  - `xgb_classifier`: Macro-F1 `0.423 ± 0.019`, Understock Recall `0.799 ± 0.105`, Overstock Recall `0.402 ± 0.139`, Obsolescence Recall `0.440 ± 0.078`.
  - `rule_only_baseline`: Macro-F1 `0.491 ± 0.022`, Understock Recall `0.695 ± 0.045`.

- **Retailer Replay Experiment (Phase 9.2 — Unseen Test Retailers, Hybrid River ARF vs. Global XGBoost):**
  - `retailer_health_beauty` (16 products): `94.93%` → **`92.06%`** (`-2.87 pp`)
  - `retailer_home_garden` (24 products): `92.38%` → **`91.89%`** (`-0.49 pp`)
  - `retailer_tech_gifts` (19 products): `82.10%` → `82.10%` (`0.00 pp`)
  - Hybrid forward WAPE improved on **2 of 3** test retailers while the gate rejected unhelpful updates.

---

## Key Limitations

1. **Simulated Inventory:** Olist has no stock-on-hand data; stock and risk labels are simulated across 5 random seeds and represent a proof of concept, not validated accuracy on a real retailer's warehouse.
2. **Intermittent Low-Volume Demand:** Individual Olist SKUs average ~1–2 units/week, where simple moving averages are highly competitive with gradient-boosted trees.
3. **Upload Scale Bounds:** Phase 8b CSV upload scores using pretrained Olist models without retraining; products outside the Olist training scale (`> p95`) or with `< 30` weeks / `> 50%` zero weeks automatically fall back to the 4-week moving average flagged **Low confidence**.
4. **Mode B (FMCG):** Not implemented in this release.
