# Phase 4: Time-Series Baseline Scores

## Time-Based Splits (8-Week Gap Enforced)

- **Train:** `2017-01-09` to `2017-12-04`
- **Val:** `2018-02-05` to `2018-04-09`
- **Test:** `2018-06-11` to `2018-08-20`

## Baseline Error Scores by Horizon

| Split | Horizon | Model | Samples | MAE | RMSE | WAPE |
|---|---:|---|---:|---:|---:|---:|
| val | +1w | naive | 930 | 1.766 | 3.163 | 75.529% |
| val | +1w | seasonal_naive | 930 | 1.959 | 3.374 | 83.809% |
| val | +1w | moving_avg_4w | 930 | 1.584 | 2.675 | 67.744% |
| val | +1w | holt_winters | 930 | 1.682 | 2.917 | 71.939% |
| val | +2w | naive | 930 | 1.871 | 3.343 | 80.407% |
| val | +2w | seasonal_naive | 930 | 2.066 | 3.536 | 88.771% |
| val | +2w | moving_avg_4w | 930 | 1.695 | 3.023 | 72.840% |
| val | +2w | holt_winters | 930 | 1.789 | 3.202 | 76.883% |
| val | +3w | naive | 930 | 2.023 | 4.029 | 84.236% |
| val | +3w | seasonal_naive | 930 | 2.200 | 4.221 | 91.626% |
| val | +3w | moving_avg_4w | 930 | 1.836 | 3.607 | 76.455% |
| val | +3w | holt_winters | 930 | 1.934 | 3.933 | 80.553% |
| val | +4w | naive | 930 | 2.114 | 4.333 | 86.991% |
| val | +4w | seasonal_naive | 930 | 2.326 | 4.538 | 95.708% |
| val | +4w | moving_avg_4w | 930 | 1.930 | 3.909 | 79.436% |
| val | +4w | holt_winters | 930 | 2.064 | 4.430 | 84.937% |
| test | +1w | naive | 930 | 1.137 | 2.032 | 93.375% |
| test | +1w | seasonal_naive | 930 | 1.974 | 3.276 | 162.191% |
| test | +1w | moving_avg_4w | 930 | 1.020 | 1.702 | 83.790% |
| test | +1w | holt_winters | 930 | 1.137 | 1.817 | 93.385% |
| test | +2w | naive | 837 | 1.173 | 2.027 | 97.906% |
| test | +2w | seasonal_naive | 837 | 2.000 | 3.153 | 166.899% |
| test | +2w | moving_avg_4w | 837 | 1.051 | 1.726 | 87.687% |
| test | +2w | holt_winters | 837 | 1.156 | 1.815 | 96.453% |
| test | +3w | naive | 744 | 1.241 | 2.181 | 104.886% |
| test | +3w | seasonal_naive | 744 | 2.034 | 3.122 | 171.932% |
| test | +3w | moving_avg_4w | 744 | 1.072 | 1.785 | 90.625% |
| test | +3w | holt_winters | 744 | 1.235 | 1.986 | 104.439% |
| test | +4w | naive | 651 | 1.267 | 2.147 | 106.178% |
| test | +4w | seasonal_naive | 651 | 2.074 | 3.166 | 173.745% |
| test | +4w | moving_avg_4w | 651 | 1.069 | 1.781 | 89.575% |
| test | +4w | holt_winters | 651 | 1.248 | 1.958 | 104.591% |