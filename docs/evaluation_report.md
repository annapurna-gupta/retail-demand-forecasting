# Phase 7: Evaluation & Explanation Report

> **Note:** Demand forecasting and sentiment signals are validated on real Olist sales and reviews. Risk classification results are a **proof of concept on simulated inventory**.

## Forecast Error by Category (Test Split, +1w Horizon)

| Category | Rows | Actual Units | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|---:|
| computers_accessories | 80 | 203 | 1.714 | 2.190 | 67.553% |
| watches_gifts | 90 | 189 | 1.663 | 2.571 | 79.175% |
| health_beauty | 100 | 161 | 1.204 | 1.893 | 74.798% |
| garden_tools | 100 | 150 | 1.182 | 1.635 | 78.798% |
| bed_bath_table | 100 | 101 | 1.031 | 1.491 | 102.122% |
| furniture_decor | 40 | 67 | 1.531 | 2.115 | 91.432% |
| perfumery | 60 | 52 | 0.900 | 1.261 | 103.808% |
| food | 10 | 40 | 2.373 | 2.980 | 59.327% |

## Forecast Error by Training Volume Bucket (Test Split, +1w Horizon)

| Volume Bucket | Rows | Mean Actual Units | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|---:|
| Low volume | 310 | 1.65 | 1.211 | 1.854 | 73.452% |
| Medium volume | 310 | 0.89 | 0.889 | 1.457 | 100.178% |
| High volume | 310 | 1.12 | 1.138 | 1.609 | 101.981% |

## Example Product Risk Explanations (Test Split)

| Product ID | Category | Predicted Risk | Explanation |
|---|---|---|---|
| `78efe838c04b...` | furniture_decor | **Healthy** | Healthy: 5.1 weeks of forecast cover, demand falling -71%, sentiment positive. |
| `18b0e642cbae...` | computers_accessories | **Understock Risk** | Understock Risk: 2.0 weeks of forecast cover, demand falling -86%, negative reviews rising. |
| `bb50f2e236e5...` | health_beauty | **Overstock Risk** | Overstock Risk: 25.4 weeks of forecast cover, demand falling -20%, sentiment positive. |
| `a92930c32794...` | watches_gifts | **Obsolescence Risk** | Obsolescence Risk: 23.4 weeks of forecast cover, demand falling -50%, negative reviews rising. |