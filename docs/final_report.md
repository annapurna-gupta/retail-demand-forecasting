# Final Project Report: AI-Powered Retail Demand Forecasting & Inventory Risk Prediction

## 1. Problem Statement
Retailers must balance stock availability against holding and write-off costs. Sales history alone reacts slowly when customer perception shifts. This project combines **weekly demand forecasting** (XGBoost), **customer review sentiment** (multilingual BERT), and **leakage-free inventory risk classification** (XGBoost) into an interactive Streamlit dashboard.

## 2. Data & Preprocessing
- **Dataset:** Olist Brazilian E-Commerce (Kaggle) — 99,441 orders (`96,478` delivered), 112,650 order items, 32,951 products, 99,224 Portuguese reviews (`2016-09` to `2018-08`).
- **Product Selection:** Filtered to `93` products with `>= 30` active weeks and `>= 50` delivered units.
- **Weekly Series (`src/data_prep.py`):** Aggregated to Monday–Sunday weeks, trimmed the incomplete trailing 3-day week (`2018-08-27..29`), zero-filled post-launch missing weeks (`39.4%` zero-demand weeks, `6,163` product-weeks total), and flagged `301` past-only demand spikes (`is_spike`).

## 3. Methods
- **NLP / Sentiment (`src/sentiment.py`):** `nlptown/bert-base-multilingual-uncased-sentiment` (batch size 32, 128-token truncation, cached to Parquet). Aligned by `review_creation_date`, smoothed over a past-only 4-week rolling window, and carried forward on sparse weeks.
- **Feature Engineering (`src/features.py`):** 40-column table with strictly `<= t` lag, 4w/8w rolling, 8w trend slope, peak tracking, Brazilian retail calendar, product metadata, and sentiment features.
- **Forecasting (`src/forecast.py`):** Per-horizon `XGBRegressor` (`+1w` to `+4w`) tuned via `TimeSeriesSplit(gap=8)` on a chronological 70/15/15 split with an 8-week gap.
- **Risk Classification (`src/risk_model.py`):** Stock simulated per product from past `roll_mean_4w` using a log-uniform `[1, 24]` week multiplier across 5 seeds (`[11, 22, 33, 44, 55]`), independent of sentiment. Future-based labels (`t+1..t+8`) used strictly for training/scoring.

## 4. Evaluation & Ablation Results

### 4.1 Sentiment Validation
- **4,808** non-empty reviews scored: **Pearson `0.7499`**, **Spearman `0.6955`** against 1–5 star ratings (monotonic progression from `-0.670` at 1 star to `+0.538` at 5 stars).

### 4.2 Demand Forecasting & Sentiment Ablation (Test Split)
| Horizon | Best Baseline (`moving_avg_4w`) WAPE | XGBoost (No Sentiment) WAPE | XGBoost (With Sentiment) WAPE | Delta (pp) |
|---:|---:|---:|---:|---:|
| +1w | **83.79%** | 89.08% | 88.66% | -0.41 pp |
| +2w | **87.69%** | 93.00% | 93.03% | +0.03 pp |
| +3w | **90.63%** | 99.74% | 102.08% | +2.34 pp |
| +4w | **89.58%** | 125.24% | 125.41% | +0.16 pp |

XGBoost outperforms Naive, Holt-Winters, and Seasonal Naive at horizons `+1w`–`+3w` and achieves lower RMSE at `+1w` (`1.648` vs. `1.702`) and `+2w` (`1.656` vs. `1.726`). Sentiment provides a small improvement at `+1w` (`-0.41 pp`) and negligible/negative impact at longer horizons.

### 4.3 Risk Classification (5 Seeds — Proof of Concept on Simulated Inventory)
| Model | Macro-F1 (mean ± std) | Understock Recall | Overstock Recall | Obsolescence Recall |
|---|---|---|---|---|
| `majority_baseline` | 0.160 ± 0.005 | 0.000 | 0.000 | 0.000 |
| `rule_only_baseline` | **0.491 ± 0.022** | 0.695 ± 0.045 | 0.394 ± 0.088 | **0.786 ± 0.000** |
| `xgb_classifier` | 0.423 ± 0.019 | **0.799 ± 0.105** | **0.402 ± 0.139** | 0.440 ± 0.078 |
| `xgb_classifier_no_sentiment` | 0.442 ± 0.037 | 0.821 ± 0.080 | 0.391 ± 0.144 | 0.460 ± 0.067 |

## 5. Retailer Layer & Replay Experiment (Phases 8b–8f, River ARF)
Each retailer workspace (`src/storage.py`) isolates cleaned weekly Parquet tables, an append-only SQLite `prediction_log`, actuals, evaluation metrics, and versioned River `ARFRegressor` correction models (`src/retailer_model.py`).

### 5.1 Unseen Test-Retailer Replay Results (`src/replay.py`)
Global XGBoost forecasters were trained with 3 held-out category groups removed, then replayed in 4-week actuals cycles:

| Test Retailer | Products | Updates Promoted / Rejected | Forward WAPE (Global) | Forward WAPE (Hybrid River ARF) | Delta (pp) |
|---|---:|---:|---:|---:|---:|
| `retailer_tech_gifts` | 19 | 1 / 4 | 82.10% | 82.10% | 0.00 pp |
| `retailer_home_garden` | 24 | 1 / 4 | 92.38% | **91.89%** | -0.49 pp |
| `retailer_health_beauty` | 16 | 1 / 4 | 94.93% | **92.06%** | -2.87 pp |

Hybrid forward WAPE beat the global model for **2 of 3** unseen test retailers, while the champion-vs-challenger gate rejected 4 unhelpful updates per retailer.

## 6. Limitations & Future Work
- **Simulated Stock:** Risk labels evaluate how well the pipeline anticipates simulated stock outcomes; real retailer inventory logs replace `simulate_stock()` only when a retailer supplies real stock.
- **Retailer Evaluation Scope:** The retailer layer is evaluated on held-out Olist category groups (replay), not live external retailers.
- **Workspace Isolation:** Workspaces separate data by design (`retailer_id`) and do not provide user authentication.
- **Scale & Intermittency:** Low-volume Olist SKUs (`~1.2` units/week in test) favour simple averages on WAPE; with under 52 weeks of history, River ARF mainly corrects level and bias rather than yearly seasonality.
- **Future Work:** Implement Mode B (FMCG with M5 + Amazon Grocery reviews and shelf-life/expiry rules), add SHAP explanations, and add authentication for cloud deployment.
