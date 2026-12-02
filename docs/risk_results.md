# Phase 6: Inventory Risk Classification Results

> **Proof of Concept on Simulated Inventory:** Stock levels and risk labels are simulated from past sales and future actual sales; these results measure how well the pipeline anticipates simulated stock outcomes, not accuracy validated on a real retailer's inventory.

- **Simulation seeds:** `[11, 22, 33, 44, 55]`
- **Train class balance (last seed):** `{'Healthy': 1285, 'Overstock Risk': 714, 'Understock Risk': 659, 'Obsolescence Risk': 68}`

## Mean and Spread Across 5 Seeds (Test Split)

| Model | Macro-F1 (mean ± std) | Macro-F1 (min–max) | Understock Recall | Overstock Recall | Obsolescence Recall | Healthy Recall |
|---|---|---|---|---|---|---|
| majority_baseline | 0.160 ± 0.005 | 0.155–0.167 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| rule_only_baseline | 0.491 ± 0.022 | 0.468–0.514 | 0.695 ± 0.045 | 0.394 ± 0.088 | 0.786 ± 0.000 | 0.282 ± 0.045 |
| xgb_classifier | 0.423 ± 0.019 | 0.401–0.452 | 0.799 ± 0.105 | 0.402 ± 0.139 | 0.440 ± 0.078 | 0.304 ± 0.042 |
| xgb_classifier_no_sentiment | 0.442 ± 0.037 | 0.403–0.494 | 0.821 ± 0.080 | 0.391 ± 0.144 | 0.460 ± 0.067 | 0.343 ± 0.040 |