"""Tests for Phase 4: feature engineering, leakage checks, time splits, and baselines."""

import numpy as np
import pandas as pd

from src.features import build_features, get_feature_columns
from src.forecast import compute_forecast_metrics, evaluate_baselines, make_time_splits


def _make_synthetic_series(n_weeks: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks = pd.date_range("2017-01-02", periods=n_weeks, freq="W-MON")
    rows = []
    sent_rows = []
    for pid, base in [("p1", 5.0), ("p2", 12.0)]:
        for i, w in enumerate(weeks):
            rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "units_sold": int(base + (i % 4)),
                    "revenue": float((base + (i % 4)) * 20.0),
                    "num_orders": int(base),
                    "avg_price": 20.0 + (i * 0.1),
                    "product_category_name": "cat_a",
                    "product_category_name_english": "cat_a_en",
                    "is_spike": 1 if i == 10 else 0,
                }
            )
            sent_rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "sentiment_smoothed": 0.2 + 0.01 * i,
                    "neg_share_smoothed": 0.1,
                    "review_count": 2 if i % 2 == 0 else 0,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(sent_rows)


def test_features_have_no_future_leakage_when_data_after_t_is_altered():
    sales_orig, sent_orig = _make_synthetic_series(n_weeks=24)
    sales_alt = sales_orig.copy()
    sent_alt = sent_orig.copy()

    cutoff_week = pd.Timestamp("2017-04-03")  # week index 13
    future_sales_mask = sales_alt["week"] > cutoff_week
    future_sent_mask = sent_alt["week"] > cutoff_week

    sales_alt.loc[future_sales_mask, "units_sold"] = 999
    sales_alt.loc[future_sales_mask, "avg_price"] = 999.0
    sales_alt.loc[future_sales_mask, "is_spike"] = 1
    sent_alt.loc[future_sent_mask, "sentiment_smoothed"] = -1.0
    sent_alt.loc[future_sent_mask, "review_count"] = 500

    feat_orig = build_features(sales_orig, sent_orig, horizon_weeks=4)
    feat_alt = build_features(sales_alt, sent_alt, horizon_weeks=4)

    feature_cols = get_feature_columns(include_sentiment=True)
    orig_up_to_t = feat_orig.loc[feat_orig["week"] <= cutoff_week, feature_cols].reset_index(drop=True)
    alt_up_to_t = feat_alt.loc[feat_alt["week"] <= cutoff_week, feature_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(orig_up_to_t, alt_up_to_t)


def test_make_time_splits_enforces_gap_weeks():
    weeks = pd.date_range("2017-01-02", periods=60, freq="W-MON")
    splits = make_time_splits(pd.Series(weeks), gap_weeks=8)

    train_end = splits["train"][1]
    val_start, val_end = splits["val"]
    test_start = splits["test"][0]

    assert (val_start - train_end).days > 8 * 7
    assert (test_start - val_end).days > 8 * 7


def test_compute_forecast_metrics_and_baselines():
    metrics = compute_forecast_metrics(np.array([2.0, 4.0, 4.0]), np.array([1.0, 5.0, 4.0]))
    assert abs(metrics["mae"] - (2.0 / 3.0)) < 1e-6
    assert abs(metrics["wape"] - 0.2) < 1e-6

    sales, sent = _make_synthetic_series(n_weeks=40)
    feat = build_features(sales, sent, horizon_weeks=4)
    splits = make_time_splits(feat["week"], gap_weeks=8)
    scores = evaluate_baselines(feat, splits, horizon_weeks=4, eval_split="test")

    assert set(scores["model"]) == {"naive", "seasonal_naive", "moving_avg_4w", "holt_winters"}
    assert set(scores["horizon"]) == {1, 2, 3, 4}
    assert len(scores) == 16
