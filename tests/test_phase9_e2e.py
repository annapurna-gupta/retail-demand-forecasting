"""Phase 9: End-to-end small-sample pipeline test (Phases 1 through 7/8)."""

import numpy as np
import pandas as pd

from src.data_prep import build_weekly_sales
from src.evaluate import format_risk_reason
from src.features import build_features
from src.forecast import evaluate_baselines, make_time_splits, train_per_horizon_xgb
from src.modes.general import select_products
from src.risk_model import generate_expanding_forecasts, train_and_eval_seed
from src.sentiment import aggregate_weekly_sentiment
from src.utils import load_config


def test_end_to_end_pipeline_on_small_sample():
    config = load_config()
    config["general"]["product_selection"] = {
        "level": "product_id",
        "min_active_weeks": 20,
        "min_total_sales": 20,
        "top_n_products": 10,
    }

    rng = np.random.default_rng(42)
    weeks = pd.date_range("2017-01-02", periods=55, freq="W-MON")

    orders_rows, items_rows, rev_rows = [], [], []
    oid = 0
    for pid in ("p1", "p2", "p3"):
        for w in weeks:
            n_sales = int(rng.integers(1, 5))
            for _ in range(n_sales):
                oid += 1
                o_str = f"o{oid}"
                orders_rows.append(
                    {
                        "order_id": o_str,
                        "order_status": "delivered",
                        "order_purchase_timestamp": w + pd.Timedelta(days=1),
                    }
                )
                items_rows.append({"order_id": o_str, "product_id": pid, "price": 40.0})
                if rng.random() < 0.4:
                    rev_rows.append(
                        {
                            "review_id": f"r{oid}",
                            "order_id": o_str,
                            "review_creation_date": w + pd.Timedelta(days=5),
                            "sentiment_score": float(rng.uniform(-0.8, 0.9)),
                            "is_negative": int(rng.random() < 0.25),
                        }
                    )

    orders = pd.DataFrame(orders_rows)
    order_items = pd.DataFrame(items_rows)
    products = pd.DataFrame(
        {"product_id": ["p1", "p2", "p3"], "product_category_name": ["cat_a", "cat_a", "cat_b"]}
    )
    cat_trans = pd.DataFrame(
        {"product_category_name": ["cat_a", "cat_b"], "product_category_name_english": ["cat_a_en", "cat_b_en"]}
    )
    reviews_scored = pd.DataFrame(rev_rows)

    # Phase 1: product selection
    selected = select_products(orders, order_items, products, config)
    assert len(selected) == 3

    # Phase 2: weekly sales
    weekly_sales = build_weekly_sales(orders, order_items, products, selected, cat_trans)
    assert not weekly_sales.empty

    # Phase 3: weekly sentiment
    weekly_sent = aggregate_weekly_sentiment(reviews_scored, order_items, weekly_sales)
    assert len(weekly_sent) == len(weekly_sales)

    # Phase 4: features & baselines
    features_df = build_features(weekly_sales, weekly_sent, horizon_weeks=4)
    splits = make_time_splits(features_df["week"], gap_weeks=8)
    base_scores = evaluate_baselines(features_df, splits, horizon_weeks=4, eval_split="test")
    assert not base_scores.empty

    # Phase 5: XGBoost forecaster
    models, fcst_scores = train_per_horizon_xgb(
        features_df, splits, horizon_weeks=4, include_sentiment=True, tune=False
    )
    assert len(models) == 4
    assert not fcst_scores.empty

    # Phase 6: expanding forecasts + risk classifier (split over labellable weeks)
    df_fcst = generate_expanding_forecasts(features_df, splits, horizon_weeks=4, n_train_blocks=2)
    risk_cutoff = df_fcst["week"].max() - pd.Timedelta(weeks=8)
    splits_risk = make_time_splits(
        df_fcst.loc[df_fcst["week"] <= risk_cutoff, "week"], gap_weeks=8
    )
    bundle, rows, y_true, y_pred = train_and_eval_seed(
        df_fcst, config, seed=11, splits=splits_risk, include_sentiment=True
    )
    assert len(rows) == 3
    assert len(y_true) == len(y_pred)

    # Phase 7: explanation formatting
    sample_row = pd.Series(
        {
            "predicted_risk": str(y_pred.iloc[0]),
            "forecast_cover_weeks": 4.5,
            "pct_change_4w": -0.1,
            "sentiment_smoothed": 0.2,
            "sentiment_change_4w": 0.0,
        }
    )
    assert len(format_risk_reason(sample_row)) > 10
