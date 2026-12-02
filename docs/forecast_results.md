# Phase 5: XGBoost Demand Forecasting & Sentiment Ablation

## Test Set Comparison (XGBoost vs. Best Baselines)

| Horizon | Model | MAE | RMSE | WAPE |
|---:|---|---:|---:|---:|
| +1w | moving_avg_4w | 1.020 | 1.702 | 83.790% |
| +1w | xgb_with_sentiment | 1.079 | 1.648 | 88.665% |
| +1w | xgb_no_sentiment | 1.084 | 1.654 | 89.077% |
| +1w | naive | 1.137 | 2.032 | 93.375% |
| +1w | holt_winters | 1.137 | 1.817 | 93.385% |
| +1w | seasonal_naive | 1.974 | 3.276 | 162.191% |
| +2w | moving_avg_4w | 1.051 | 1.726 | 87.687% |
| +2w | xgb_no_sentiment | 1.114 | 1.657 | 93.003% |
| +2w | xgb_with_sentiment | 1.115 | 1.656 | 93.028% |
| +2w | holt_winters | 1.156 | 1.815 | 96.453% |
| +2w | naive | 1.173 | 2.027 | 97.906% |
| +2w | seasonal_naive | 2.000 | 3.153 | 166.899% |
| +3w | moving_avg_4w | 1.072 | 1.785 | 90.625% |
| +3w | xgb_no_sentiment | 1.180 | 1.805 | 99.742% |
| +3w | xgb_with_sentiment | 1.207 | 1.798 | 102.079% |
| +3w | holt_winters | 1.235 | 1.986 | 104.439% |
| +3w | naive | 1.241 | 2.181 | 104.886% |
| +3w | seasonal_naive | 2.034 | 3.122 | 171.932% |
| +4w | moving_avg_4w | 1.069 | 1.781 | 89.575% |
| +4w | holt_winters | 1.248 | 1.958 | 104.591% |
| +4w | naive | 1.267 | 2.147 | 106.178% |
| +4w | xgb_no_sentiment | 1.495 | 1.917 | 125.244% |
| +4w | xgb_with_sentiment | 1.497 | 1.921 | 125.409% |
| +4w | seasonal_naive | 2.074 | 3.166 | 173.745% |

## Sentiment Ablation Summary (Test Split)

| Horizon | WAPE (No Sentiment) | WAPE (With Sentiment) | Delta WAPE (pp) |
|---:|---:|---:|---:|
| +1w | 89.077% | 88.665% | -0.41 pp |
| +2w | 93.003% | 93.028% | +0.03 pp |
| +3w | 99.742% | 102.079% | +2.34 pp |
| +4w | 125.244% | 125.409% | +0.16 pp |