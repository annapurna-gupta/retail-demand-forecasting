# 5-Minute Demo Walkthrough Script (Phase 9)

## 0:00 – 0:45 | Problem & Architecture
- Launch the dashboard: `.venv\Scripts\python.exe -m streamlit run app/app.py`
- Point out the top banner: **Demand forecasts & BERT sentiment are validated on real Olist data; risk labels are a proof of concept on simulated inventory.**
- Briefly explain the pipeline: Olist sales + Portuguese reviews → multilingual BERT + weekly features → 4-week XGBoost forecasts + simulated-stock risk classifier.

## 0:45 – 2:00 | Overview Tab
- Show the 4 colour-coded KPI cards (**Understock** red, **Overstock** orange, **Obsolescence** grey, **Healthy** green) and bar chart across the 93 products.
- Filter the table by category and risk type to show top at-risk SKUs.

## 2:00 – 3:30 | Product Detail & Review Insights (One Product Per Risk Class)
Walk through the 4 representative test products from `docs/evaluation_report.md`:
1. **Healthy** (`78efe838c0...`, `furniture_decor`): *"5.1 weeks of forecast cover, demand falling -71%, sentiment positive."*
2. **Understock Risk** (`18b0e642cb...`, `computers_accessories`): *"2.0 weeks of forecast cover, demand falling -86%, negative reviews rising."*
3. **Overstock Risk** (`bb50f2e236...`, `health_beauty`): *"25.4 weeks of forecast cover, demand falling -20%, sentiment positive."*
4. **Obsolescence Risk** (`a92930c327...`, `watches_gifts`): *"23.4 weeks of forecast cover, demand falling -50%, negative reviews rising."*
- Open **Review Insights** for the Understock/Obsolescence product to show negative Portuguese reviews and top complaint words.

## 3:30 – 4:15 | What-If Stock Simulator
- Adjust the stock slider down and up to show the live XGBoost risk classifier updating the badge and explanation in real time.

## 4:15 – 5:00 | Upload & Predict (CSV) Tab (Phase 8b)
- Show the downloadable templates, column auto-mapping, date-format preview, per-product model routing (XGBoost with/without sentiment vs. Low-confidence baseline vs. Stock not provided), and CSV export.
