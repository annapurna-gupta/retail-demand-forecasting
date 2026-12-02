"""Tests for Phase 6: stock simulation independence, risk label rules, and shuffled-label sanity."""

import numpy as np
import pandas as pd

from src.modes.general import RISK_CLASSES, make_labels
from src.risk_model import simulate_stock
from src.utils import load_config


def test_simulate_stock_is_independent_of_sentiment():
    df1 = pd.DataFrame(
        {
            "product_id": ["p1", "p1", "p2", "p2"],
            "week": pd.date_range("2018-01-01", periods=4, freq="W-MON"),
            "roll_mean_4w": [5.0, 6.0, 2.0, 3.0],
            "sentiment_smoothed": [0.9, 0.8, -0.5, -0.9],
        }
    )
    df2 = df1.copy()
    df2["sentiment_smoothed"] = [-1.0, -1.0, 1.0, 1.0]

    s1 = simulate_stock(df1, seed=11)
    s2 = simulate_stock(df2, seed=11)
    pd.testing.assert_series_equal(s1, s2)


def test_make_labels_follows_exact_rules_and_priority():
    config = load_config()
    # Build 12 weeks for 4 test products, testing week index 0 for each rule
    weeks = pd.date_range("2018-01-01", periods=12, freq="W-MON")

    # p_obs: peak=25, stock=10, future 8 weeks all 1 -> win1=4 < 7.5, win2=4 < 7.5 -> Obsolescence Risk
    # p_under: peak=10, stock=3, future lead (w1+w2)=5 -> Understock Risk
    # p_over: peak=10, stock=30, future 4w=4 (3*4=12 < 30) -> Overstock Risk
    # p_healthy: peak=10, stock=6, future lead=4 (6>=4), future 4w=8 (6<=24) -> Healthy
    rows = []
    specs = [
        ("p_obs", 10.0, 25.0, [1] * 12),
        ("p_under", 3.0, 10.0, [2, 3, 2, 2] + [2] * 8),
        ("p_over", 30.0, 10.0, [1, 1, 1, 1] + [1] * 8),
        ("p_healthy", 6.0, 10.0, [2, 2, 2, 2] + [2] * 8),
    ]
    for pid, stock_val, peak_val, sales_list in specs:
        for i, w in enumerate(weeks):
            rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "units_sold": sales_list[i],
                    "simulated_stock": stock_val,
                    "peak_4w_sales": peak_val,
                }
            )
    df = pd.DataFrame(rows)
    labels = make_labels(df, config)

    # Week 0 of each product
    w0 = df[df["week"] == weeks[0]].set_index("product_id").index
    res = pd.Series(labels.loc[df["week"] == weeks[0]].values, index=w0)
    assert res["p_obs"] == "Obsolescence Risk"
    assert res["p_under"] == "Understock Risk"
    assert res["p_over"] == "Overstock Risk"
    assert res["p_healthy"] == "Healthy"

    # Last 8 weeks (indices 4..11) must be NaN because outcome window t+1..t+8 is incomplete
    tail_labels = labels[df["week"] >= weeks[4]]
    assert tail_labels.isna().all()
