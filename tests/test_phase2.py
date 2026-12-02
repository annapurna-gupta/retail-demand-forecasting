"""Tests for Phase 2: weekly sales cleaning, zero-filling, and past-only spike flagging."""

import pandas as pd

from src.data_prep import build_weekly_sales, flag_spikes_past_only


def test_build_weekly_sales_fills_zero_weeks_and_excludes_cancelled():
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "order_status": ["delivered", "canceled", "delivered", "delivered"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-01-02",  # Week of 2018-01-01 (Mon)
                    "2018-01-09",  # Canceled -> excluded
                    "2018-01-23",  # Week of 2018-01-22 (Mon) -> leaves 2018-01-08 & 2018-01-15 as zero weeks
                    "2018-01-28",  # Sunday of week 2018-01-22 -> complete week
                ]
            ),
        }
    )
    order_items = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "product_id": ["p1", "p1", "p1", "p1"],
            "price": [50.0, 50.0, 60.0, 60.0],
        }
    )
    products = pd.DataFrame(
        {"product_id": ["p1"], "product_category_name": ["beleza_saude"]}
    )
    selected = pd.DataFrame({"product_id": ["p1"]})

    weekly = build_weekly_sales(orders, order_items, products, selected)

    assert len(weekly) == 4  # 2018-01-01, 2018-01-08, 2018-01-15, 2018-01-22
    assert list(weekly["units_sold"]) == [1, 0, 0, 2]
    assert list(weekly["revenue"]) == [50.0, 0.0, 0.0, 120.0]
    assert list(weekly["avg_price"]) == [50.0, 50.0, 50.0, 60.0]


def test_build_weekly_sales_drops_incomplete_trailing_week():
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "order_status": ["delivered", "delivered"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-01-07",  # Sunday of week 2018-01-01
                    "2018-01-09",  # Tuesday of week 2018-01-08 (incomplete week)
                ]
            ),
        }
    )
    order_items = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "product_id": ["p1", "p1"],
            "price": [20.0, 20.0],
        }
    )
    products = pd.DataFrame(
        {"product_id": ["p1"], "product_category_name": ["cat1"]}
    )
    selected = pd.DataFrame({"product_id": ["p1"]})

    weekly = build_weekly_sales(orders, order_items, products, selected)
    assert len(weekly) == 1
    assert weekly.iloc[0]["week"] == pd.Timestamp("2018-01-01")


def test_flag_spikes_past_only_has_no_future_leakage():
    weeks = pd.date_range("2018-01-01", periods=10, freq="W-MON")
    df_orig = pd.DataFrame(
        {
            "product_id": ["p1"] * 10,
            "week": weeks,
            "units_sold": [2, 2, 2, 2, 2, 10, 2, 2, 2, 2],
        }
    )
    df_altered = df_orig.copy()
    # Alter all data after index 5 (week t=5)
    df_altered.loc[6:, "units_sold"] = 999

    spikes_orig = flag_spikes_past_only(df_orig, group_col="product_id")
    spikes_alt = flag_spikes_past_only(df_altered, group_col="product_id")

    # Week 5 is a spike, and weeks 0..5 must be identical when future data is altered
    assert spikes_orig.iloc[5] == 1
    assert list(spikes_orig.iloc[:6]) == list(spikes_alt.iloc[:6])
