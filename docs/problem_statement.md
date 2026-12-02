# Problem Statement & Scope Definitions

## Problem Statement

Retailers face a dual inventory challenge: holding too much stock ties up working capital and risks write-offs on slowing products, while holding too little stock causes stock-outs and lost sales. Traditional demand forecasting relies solely on historical sales, which reacts slowly when customer perception shifts (e.g., emerging product defects, shipping complaints, or declining satisfaction).

This project builds an **AI-Powered Retail Demand Forecasting & Inventory Risk Prediction** system that combines:
1. **Weekly demand forecasting** (XGBoost regressor over lag, rolling, trend, and calendar features) for the next 4 weeks (2 weeks in FMCG mode).
2. **Customer sentiment signals** (pretrained multilingual/Portuguese BERT for Olist; English BERT for FMCG) extracted from customer reviews.
3. **Leakage-free inventory risk classification** (XGBoost classifier) assigning each product-week into **Healthy**, **Understock Risk**, **Overstock Risk**, or **Obsolescence Risk** (plus **Expiry Risk** in FMCG mode).

**Core idea:** Sales tell you *what happened*; reviews tell you *why it may change*. Combining them provides an earlier warning than sales alone.

### Scope Guard
- **In scope:** Demand forecasting, BERT sentiment scoring, simulated-stock risk classification, ablation study, and a Streamlit dashboard.
- **Out of scope:** Real-time streaming, automated purchase orders, multi-warehouse optimisation, user authentication, and cloud-scale deployment.

---

## Fixed Risk Label Definitions (Mode A: General Retail / Olist)

Labels are computed **only** from actual future sales in the outcome window (weeks `t+1` to `t+8`) and simulated stock `S` at the end of week `t`, strictly for training and evaluation. They are **never** exposed to the model as input features.

Let:
- `S` = simulated stock on hand at the end of week `t`
- `D(k)` = actual units sold in week `k`
- `L` = supplier lead time in weeks (default `2`, configured in `config.yaml`)
- `Peak` = highest 4-week sales total reached up to and including week `t` (past data only)

**Order of evaluation** (first matching rule wins):
1. **Obsolescence Risk:** `S > 0`, `Peak >= 20` units (4-week total), and actual sales in **both** weeks `t+1..t+4` and weeks `t+5..t+8` stay below `30%` of `Peak`. *(Sales only; sentiment is never used.)*
2. **Understock Risk:** `S < D(t+1) + ... + D(t+L)` (stock runs out before a replenishment order can arrive).
3. **Overstock Risk:** `S > 3 * (D(t+1) + ... + D(t+4))` (stock exceeds 3x next-4-week sales, or ~12 weeks of cover; also applies if future 4-week sales are 0 and `S > 0`).
4. **Healthy:** None of the above.

Weeks within 8 weeks of the end of the dataset cannot be labelled and are excluded from training and evaluation. An 8-week gap is enforced between train, validation, and test splits.

---

## Success Criteria

1. **Forecasting:** XGBoost forecaster beats the best baseline (Naive, Seasonal Naive, 4-week Moving Average, Holt-Winters) on **WAPE** on the held-out test period at **each** of the 4 weekly horizons (`+1`, `+2`, `+3`, `+4`), with MAE and RMSE also reported.
2. **Ablation:** Clearly quantify whether adding BERT sentiment features improves demand forecasts or risk detection (reported honestly even if the gain is small).
3. **Risk Classification:** XGBoost classifier beats the rule-only baseline (label rules applied to forecasts) on **macro-F1**, reported as **mean and spread across at least 5 simulation seeds**, framed explicitly as a **proof of concept on simulated inventory**.
4. **End-to-End Reproducibility:** Single-command pipeline execution and a Streamlit dashboard displaying forecasts, sentiment trends, and risk flags.
