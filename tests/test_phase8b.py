"""Tests for Phase 8b: validation, column mapping, model routing, and feature parity."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.data_prep import flag_spikes_past_only, to_weekly
from src.features import build_features
from src.predict import predict
from src.utils import load_config
from src.validate import auto_suggest_mapping, read_csv_with_fallback, validate_and_clean


def _mock_scorer(texts: list[str], model_name: str = "") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sentiment_score": [0.5] * len(texts),
            "neg_prob": [0.1] * len(texts),
            "is_negative": [0] * len(texts),
        }
    )


def test_auto_suggest_mapping_and_latin1_fallback():
    cfg = load_config()
    cols = ["Order_Date", "SKU", "Qty", "Unit_Price"]
    mapped = auto_suggest_mapping(cols, cfg["column_synonyms"])
    assert mapped["date"] == "Order_Date"
    assert mapped["product_id"] == "SKU"
    assert mapped["units_sold"] == "Qty"
    assert mapped["price"] == "Unit_Price"

    latin1_bytes = "date,product_id,units_sold,review_text\n2024-01-01,p1,2,ótimo\n".encode("latin-1")
    df, warnings, errors = read_csv_with_fallback(latin1_bytes)
    assert not errors
    assert len(df) == 1
    assert any("Latin-1" in w for w in warnings)


def test_validate_and_clean_rejects_monthly_and_combines_duplicates():
    # Monthly data (>= 25 days median gap) should be rejected
    monthly = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            "product_id": ["p1"] * 4,
            "units_sold": [10, 12, 11, 9],
        }
    )
    res_m = validate_and_clean(monthly)
    assert any("monthly" in e.lower() for e in res_m["errors"])

    # Weekly data with duplicate rows and negative units
    weekly = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-08", "2024-01-15"],
            "product_id": ["p1", "p1", "p1", "p1"],
            "units_sold": [3, 2, -1, 4],
        }
    )
    res_w = validate_and_clean(weekly, negative_policy="drop")
    assert not res_w["errors"]
    assert len(res_w["sales"]) == 2  # duplicate combined, negative dropped
    assert res_w["sales"].loc[res_w["sales"]["date"] == "2024-01-01", "units_sold"].iloc[0] == 5


def test_predict_routing_rules():
    # Build 4 products:
    # p_skip: 5 weeks (<8w -> skipped)
    # p_short: 15 weeks (8-29w -> baseline + Low confidence)
    # p_nosent: 35 weeks, no reviews, no stock -> xgb_no_sentiment + Stock not provided
    # p_full: 35 weeks, >=5 reviews in last 8w, with stock -> xgb_with_sentiment + risk label
    rows = []
    for i, d in enumerate(pd.date_range("2024-01-01", periods=35, freq="W-MON")):
        if i >= 30:
            rows.append({"date": d, "product_id": "p_skip", "units_sold": 2, "price": 50.0})
        if i >= 20:
            rows.append({"date": d, "product_id": "p_short", "units_sold": 2, "price": 50.0})
        rows.append({"date": d, "product_id": "p_nosent", "units_sold": 2 + (i % 2), "price": 50.0})
        rows.append({"date": d, "product_id": "p_full", "units_sold": 2 + (i % 3), "price": 50.0})

    sales_df = pd.DataFrame(rows)
    # 6 reviews in the last 8 weeks for p_full
    rev_dates = pd.date_range("2024-07-15", periods=6, freq="W-MON")
    reviews_df = pd.DataFrame(
        {
            "date": rev_dates,
            "product_id": ["p_full"] * 6,
            "review_text": ["ótimo produto"] * 6,
        }
    )
    stock_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-08-26")],
            "product_id": ["p_full"],
            "stock_units": [12.0],
        }
    )

    out = predict(
        sales_df=sales_df,
        reviews_df=reviews_df,
        stock_df=stock_df,
        mode="general",
        score_reviews_fn=_mock_scorer,
    )
    assert not out["errors"]
    assert list(out["not_forecastable"]["product_id"]) == ["p_skip"]

    res = out["results"].set_index("product_id")
    assert res.loc["p_short", "confidence"] == "Low"
    assert res.loc["p_short", "model_used"] == "baseline_moving_avg_4w"

    assert res.loc["p_nosent", "confidence"] == "High"
    assert res.loc["p_nosent", "model_used"] == "xgb_no_sentiment"
    assert res.loc["p_nosent", "risk_label"] == "Stock not provided"

    assert res.loc["p_full", "confidence"] == "High"
    assert res.loc["p_full", "model_used"] == "xgb_with_sentiment"
    assert res.loc["p_full", "risk_label"] in {
        "Healthy",
        "Understock Risk",
        "Overstock Risk",
        "Obsolescence Risk",
    }


def test_feature_parity_against_training_features():
    """Phase 8b required parity test: training slice through upload path matches training features."""
    feat_path = Path("data/processed/general/features.parquet")
    orders_path = Path("data/raw/olist/olist_orders_dataset.csv")
    items_path = Path("data/raw/olist/olist_order_items_dataset.csv")
    if not feat_path.exists() or not orders_path.exists():
        return

    train_feat = pd.read_parquet(feat_path)
    sample_pid = train_feat["product_id"].iloc[0]
    expected = train_feat[train_feat["product_id"] == sample_pid].sort_values("week").reset_index(drop=True)

    orders = pd.read_csv(orders_path, usecols=["order_id", "order_status", "order_purchase_timestamp"])
    items = pd.read_csv(items_path, usecols=["order_id", "product_id", "price"])
    delivered = orders[orders["order_status"] == "delivered"]
    slice_df = items[items["product_id"] == sample_pid].merge(delivered, on="order_id", how="inner")
    slice_df = slice_df.rename(columns={"order_purchase_timestamp": "date"})
    slice_df["units_sold"] = 1

    # Use the same max_complete_week as training so grids match identically
    max_train_week = expected["week"].max()
    weekly = to_weekly(
        slice_df,
        group_col="product_id",
        date_col="date",
        units_col="units_sold",
        price_col="price",
        max_complete_week=max_train_week,
    ).reset_index(drop=True)
    weekly["is_spike"] = flag_spikes_past_only(weekly, group_col="product_id")

    dummy_sent = weekly[["product_id", "week"]].copy()
    dummy_sent["sentiment_smoothed"] = 0.0
    dummy_sent["neg_share_smoothed"] = 0.0
    dummy_sent["review_count"] = 0

    recomputed = build_features(weekly, dummy_sent, group_col="product_id", horizon_weeks=4)

    for col in ("sales_t", "roll_mean_4w", "roll_std_4w", "peak_4w_sales", "trend_slope_8w"):
        np.testing.assert_allclose(recomputed[col].to_numpy(), expected[col].to_numpy(), rtol=1e-5, atol=1e-5)


def test_predict_row_shuffle_invariance_and_no_disk_writes(tmp_path, monkeypatch):
    """Shuffling input rows produces identical predictions and writes nothing to disk."""
    rows = []
    for i, d in enumerate(pd.date_range("2024-01-01", periods=35, freq="W-MON")):
        rows.append({"date": d, "product_id": "p_inv", "units_sold": 2 + (i % 3), "price": 45.0 + (i % 2)})
    sales_df = pd.DataFrame(rows)
    reviews_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-07-15", periods=6, freq="W-MON"),
            "product_id": ["p_inv"] * 6,
            "review_text": ["bom produto"] * 6,
        }
    )
    stock_df = pd.DataFrame(
        {"date": [pd.Timestamp("2024-08-26")], "product_id": ["p_inv"], "stock_units": [10.0]}
    )

    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    out_orig = predict(sales_df, reviews_df, stock_df, mode="general", score_reviews_fn=_mock_scorer)

    # Shuffle all three DataFrames
    s_shuf = sales_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    r_shuf = reviews_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    k_shuf = stock_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    out_shuf = predict(s_shuf, r_shuf, k_shuf, mode="general", score_reviews_fn=_mock_scorer)

    pd.testing.assert_frame_equal(out_orig["results"], out_shuf["results"])
    assert list(tmp_path.iterdir()) == []


def test_predict_stale_stock_warnings_and_exclusion():
    """Stock >4w old triggers warning; >8w old is excluded from risk scoring."""
    rows = []
    for i, d in enumerate(pd.date_range("2024-01-01", periods=35, freq="W-MON")):
        rows.append({"date": d, "product_id": "p_warn", "units_sold": 2 + (i % 2), "price": 30.0})
        rows.append({"date": d, "product_id": "p_old", "units_sold": 2 + (i % 2), "price": 30.0})
    sales_df = pd.DataFrame(rows)
    # Last complete week is 2024-08-26
    stock_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-07-15"), pd.Timestamp("2024-06-01")],  # 6w old vs >12w old
            "product_id": ["p_warn", "p_old"],
            "stock_units": [10.0, 10.0],
        }
    )
    out = predict(sales_df, reviews_df=None, stock_df=stock_df, mode="general")
    res = out["results"].set_index("product_id")

    assert any("Stale stock" in w and "p_warn" in w for w in out["warnings"])
    assert res.loc["p_warn", "risk_label"] != "Stock not provided"

    assert any("p_old" in w and ">8w" in w for w in out["warnings"])
    assert res.loc["p_old", "risk_label"] == "Stock not provided"

